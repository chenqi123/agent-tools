from __future__ import annotations

import importlib
import inspect
import json
import platform
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class PackageStatus:
    name: str
    installed: bool
    version: str = ""
    error: str = ""


def _check_package(name: str) -> PackageStatus:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return PackageStatus(name=name, installed=False, error=repr(exc))
    version = getattr(module, "__version__", "")
    return PackageStatus(name=name, installed=True, version=str(version or "unknown"))


def _check_torch_details() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"installed": False, "error": repr(exc)}
    return {
        "installed": True,
        "version": str(getattr(torch, "__version__", "")),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": str(getattr(torch.version, "cuda", "") or ""),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
    }


def _check_sft_trainer_signature() -> dict[str, Any]:
    try:
        from trl import SFTTrainer
    except Exception as exc:
        return {"available": False, "error": repr(exc)}
    signature = inspect.signature(SFTTrainer.__init__)
    params = list(signature.parameters.keys())
    return {
        "available": True,
        "supports_tokenizer": "tokenizer" in signature.parameters,
        "supports_processing_class": "processing_class" in signature.parameters,
        "supports_dataset_text_field": "dataset_text_field" in signature.parameters,
        "supports_max_seq_length": "max_seq_length" in signature.parameters,
        "signature": str(signature),
        "param_names": params,
    }


def _python_recommendation() -> dict[str, Any]:
    major = sys.version_info.major
    minor = sys.version_info.minor
    recommended = major == 3 and minor in (10, 11)
    return {
        "version": sys.version.split()[0],
        "recommended": recommended,
        "note": "Recommended Python versions are 3.10 and 3.11 for this training stack.",
    }


def main() -> int:
    package_names = [
        "yaml",
        "torch",
        "transformers",
        "datasets",
        "accelerate",
        "peft",
        "trl",
        "bitsandbytes",
        "sentencepiece",
        "openai",
        "orjson",
        "numpy",
        "wandb",
        "vllm",
    ]
    packages = [_check_package(name) for name in package_names]
    payload = {
        "python": _python_recommendation(),
        "platform": platform.platform(),
        "packages": [asdict(item) for item in packages],
        "torch": _check_torch_details(),
        "trl_sft_trainer": _check_sft_trainer_signature(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
