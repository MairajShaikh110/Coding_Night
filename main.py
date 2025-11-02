from __future__ import annotations
import argparse
import json
import os
import sys
import pickle
from typing import Any, Dict, List, Optional, Tuple
import numpy as _np

#!/usr/bin/env python3
"""
Simple CLI for exploring ML models in a project.

Usage examples:
    python main.py list
    python main.py info --model models/iris.pkl
    python main.py predict --model models/iris.pkl --input '[ [5.1, 3.5, 1.4, 0.2] ]'

Supported model file types (best-effort):
    - pickle (.pkl, .pickle)
    - joblib (.joblib)
    - torch (.pt, .pth)  [requires torch]
    - onnx (.onnx)       [requires onnxruntime]

This is intentionally lightweight and defensive: optional imports are attempted only
when needed and informative errors are raised when a format can't be handled.
"""


# Optional heavy deps are imported only when needed
_try_imports: Dict[str, Any] = {}


def try_import(name: str):
        if name in _try_imports:
                return _try_imports[name]
        try:
                module = __import__(name)
        except Exception:
                module = None
        _try_imports[name] = module
        return module


SUPPORTED_EXTS = {
        ".pkl": "pickle",
        ".pickle": "pickle",
        ".joblib": "joblib",
        ".pt": "torch",
        ".pth": "torch",
        ".onnx": "onnx",
}


def models_dir() -> str:
        return os.environ.get("MODELS_DIR", "models")


def find_models(directory: Optional[str] = None) -> List[str]:
        directory = directory or models_dir()
        if not os.path.exists(directory):
                return []
        files = []
        for root, _, filenames in os.walk(directory):
                for fn in filenames:
                        ext = os.path.splitext(fn)[1].lower()
                        if ext in SUPPORTED_EXTS:
                                files.append(os.path.join(root, fn))
        return sorted(files)


def model_info(path: str) -> Dict[str, Any]:
        info: Dict[str, Any] = {}
        info["path"] = path
        info["exists"] = os.path.exists(path)
        if info["exists"]:
                info["size_bytes"] = os.path.getsize(path)
                ext = os.path.splitext(path)[1].lower()
                info["format"] = SUPPORTED_EXTS.get(ext, "unknown")
                # look for metadata JSON next to model file
                meta_path = os.path.splitext(path)[0] + ".meta.json"
                if os.path.exists(meta_path):
                        try:
                                with open(meta_path, "r", encoding="utf-8") as f:
                                        info["metadata"] = json.load(f)
                        except Exception as e:
                                info["metadata_error"] = str(e)
        return info


def load_model(path: str):
        ext = os.path.splitext(path)[1].lower()
        fmt = SUPPORTED_EXTS.get(ext)
        if fmt == "pickle":
                with open(path, "rb") as f:
                        return pickle.load(f)
        if fmt == "joblib":
                joblib = try_import("joblib")
                if joblib is None:
                        raise RuntimeError("joblib is required to load .joblib files (install joblib or scikit-learn)")
                return joblib.load(path)
        if fmt == "torch":
                torch = try_import("torch")
                if torch is None:
                        raise RuntimeError("torch is required to load .pt/.pth files (install torch)")
                # load with torch.load; if it's a state_dict, return it as-is
                return torch.load(path, map_location="cpu")
        if fmt == "onnx":
                onnxruntime = try_import("onnxruntime")
                if onnxruntime is None:
                        raise RuntimeError("onnxruntime is required to run .onnx models (install onnxruntime)")
                sess = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
                return sess
        raise RuntimeError(f"Unsupported model format for file: {path}")


def predict_with_model(model: Any, data: Any):
        # ONNX Runtime
        import numpy as _np  # typically available; if not, user must install numpy
        if type(model).__name__ == "InferenceSession" or hasattr(model, "run"):
                # assume onnx runtime session
                sess = model
                input_names = [i.name for i in sess.get_inputs()]
                # simple heuristic: if single input, bind the whole data
                feed = {}
                if isinstance(data, dict):
                        # map keys
                        for k, v in data.items():
                                if k in input_names:
                                        feed[k] = _np.array(v)
                else:
                        if len(input_names) == 1:
                                feed[input_names[0]] = _np.array(data)
                        else:
                                raise RuntimeError("ONNX model expects multiple named inputs; provide a JSON object mapping input names to arrays")
                outputs = sess.run(None, feed)
                # try to make outputs JSON-serializable
                return [to_py(o) for o in outputs]
        # PyTorch tensors or state_dict
        if try_import("torch") is not None and hasattr(model, "forward"):
                torch = try_import("torch")
                model.eval()
                with torch.no_grad():
                        arr = _ensure_numpy_array(data)
                        inp = torch.from_numpy(arr).float()
                        out = model(inp)
                        if hasattr(out, "numpy"):
                                return to_py(out.numpy())
                        else:
                                return to_py(out)
        # scikit-learn-like estimator with predict
        if hasattr(model, "predict"):
                arr = _ensure_numpy_array(data)
                preds = model.predict(arr)
                return to_py(preds)
        # callable
        if callable(model):
                try:
                        res = model(data)
                        return to_py(res)
                except Exception:
                        # try with numpy array
                        arr = _ensure_numpy_array(data)
                        res = model(arr)
                        return to_py(res)
        raise RuntimeError("Model is not callable and no known prediction path is available")


def _ensure_numpy_array(data: Any):
        try:
                import numpy as _np  # ensure numpy is available in this scope
        except Exception:
                raise RuntimeError("numpy is required for prediction input processing (install numpy)")
        if isinstance(data, _np.ndarray):
                return data
        if isinstance(data, list):
                return _np.array(data)
        if isinstance(data, dict):
                # common case: {"input": [[...],[...]]} -> try to find first array-like value
                for v in data.values():
                        if isinstance(v, list):
                                return _np.array(v)
                raise RuntimeError("Cannot convert provided JSON object to numeric array for prediction")
        return _np.array(data)

def to_py(x: Any):
        # Convert numpy arrays/tensors to python natives
        try:
                import numpy as _np
        except Exception:
                _np = None
        if _np is not None and isinstance(x, _np.ndarray):
                return x.tolist()
        # torch tensor?
        torch = try_import("torch")
        if torch is not None and isinstance(x, torch.Tensor):
                return x.detach().cpu().numpy().tolist()
        # basic types are fine
        if isinstance(x, (list, dict, str, int, float, bool)) or x is None:
                return x
        # try to convert via __array__ or tolist()
        try:
                if hasattr(x, "tolist"):
                        return x.tolist()
        except Exception:
                pass
        try:
                return json.loads(json.dumps(str(x)))
        except Exception:
                return str(x)


def load_json_input(s: str) -> Any:
        # If s is a path to an existing file, load it, else parse as JSON string
        if os.path.exists(s):
                with open(s, "r", encoding="utf-8") as f:
                        return json.load(f)
        return json.loads(s)


def cmd_list(args):
        models = find_models(args.dir)
        if not models:
                print("No models found in", args.dir)
                return 0
        for m in models:
                print(m)
        return 0


def cmd_info(args):
        info = model_info(args.model)
        print(json.dumps(info, indent=2))
        return 0


def cmd_predict(args):
        if not os.path.exists(args.model):
                print("Model file not found:", args.model, file=sys.stderr)
                return 2
        try:
                data = load_json_input(args.input)
        except Exception as e:
                print("Failed to parse input JSON:", e, file=sys.stderr)
                return 2
        try:
                model = load_model(args.model)
        except Exception as e:
                print("Failed to load model:", e, file=sys.stderr)
                return 2
        try:
                out = predict_with_model(model, data)
        except Exception as e:
                print("Prediction failed:", e, file=sys.stderr)
                return 2
        print(json.dumps(out, indent=2))
        return 0


def build_parser():
        p = argparse.ArgumentParser(prog="ml-model-explorer", description="Explore and run ML models locally")
        sub = p.add_subparsers(dest="cmd", required=True)
        p_list = sub.add_parser("list", help="List discovered models")
        p_list.add_argument("--dir", default=models_dir(), help="Directory to search for models")
        p_list.set_defaults(func=cmd_list)

        p_info = sub.add_parser("info", help="Show info about a model file")
        p_info.add_argument("--model", required=True, help="Path to model file")
        p_info.set_defaults(func=cmd_info)

        p_pred = sub.add_parser("predict", help="Run a simple prediction using the model")
        p_pred.add_argument("--model", required=True, help="Path to model file")
        p_pred.add_argument("--input", required=True, help="JSON string or path to JSON file containing input data")
        p_pred.set_defaults(func=cmd_predict)

        return p


def main(argv: Optional[List[str]] = None) -> int:
        argv = argv if argv is not None else sys.argv[1:]
        parser = build_parser()
        args = parser.parse_args(argv)
        return args.func(args)


if __name__ == "__main__":
        raise SystemExit(main())