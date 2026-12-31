#!/usr/bin/env python3
"""Build-time environment verifier for Python 3.11 + PyTorch 2.4 + Boltz-2 + cuEquivariance 0.8.0."""
import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

SPEC = [
    ("torch", "torch", "prefix", "2.4."),
    ("rdkit", "rdkit", "exact", "2024.9.4"),
    ("pytorch_lightning", "pytorch-lightning", "exact", "2.5.5"),
    ("scipy", "scipy", "exact", "1.13.1"),
    ("opt_einsum", "opt-einsum", "exact", "3.4.0"),
    ("hydra", "hydra-core", "exact", "1.3.2"),
    ("tree", "dm-tree", "exact", "0.1.8"),
    ("einops", "einops", "exact", "0.8.0"),
    ("einx", "einx", "exact", "0.3.0"),
    ("mashumaro", "mashumaro", "exact", "3.14"),
    ("Bio", "biopython", "exact", "1.84"),
    ("gemmi", "gemmi", "exact", "0.6.5"),
    ("chembl_structure_pipeline", "chembl-structure-pipeline", "exact", "1.2.2"),
    ("ihm", "ihm", "exact", "2.13"),
    ("numba", "numba", "exact", "0.61.0"),
    ("antlr4", "antlr4-python3-runtime", "exact", "4.9.3"),
    ("modelcif", "modelcif", "exact", "1.2"),
    ("fairscale", "fairscale", "exact", "0.4.13"),
    ("omegaconf", "omegaconf", "exact", "2.3.0"),
    ("torchmetrics", "torchmetrics", "exact", "1.4.3"),
    ("yaml", "PyYAML", "exact", "6.0.2"),
    ("pandas", "pandas", "exact", "2.2.3"),
    ("sklearn", "scikit-learn", "exact", "1.5.2"),
    ("frozenlist", "frozenlist", "prefix", ""),
    ("msgpack", "msgpack", "prefix", ""),
    ("pynvml", "nvidia-ml-py", "prefix", ""),
    ("PIL", "pillow", "prefix", ""),
    ("platformdirs", "platformdirs", "prefix", ""),
    ("setuptools", "setuptools", "prefix", ""),
    ("six", "six", "prefix", ""),
    ("typing_extensions", "typing-extensions", "prefix", ""),
    ("cuequivariance", "cuequivariance", "exact", "0.8.0"),
    ("cuequivariance_torch", "cuequivariance-torch", "exact", "0.8.0"),
    ("cuequivariance_ops", "cuequivariance-ops-cu12", "exact", "0.8.0"),
    ("cuequivariance_ops_torch", "cuequivariance-ops-torch-cu12", "exact", "0.8.0"),
    ("boltz", "boltz", "prefix", ""),
]


def norm(v: str) -> str:
    return ".".join(str(int(s)) if s.isdigit() else s for s in str(v).split("."))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    assert py_ver.startswith("3.11."), f"Expected Python 3.11, got {py_ver}"

    errors = []
    results = []
    for mod_name, dist_name, mode, want in SPEC:
        try:
            ver = importlib.metadata.version(dist_name)
            ok = (norm(ver) == norm(want)) if mode == "exact" else ver.startswith(want)
            note = "imported"
            if mod_name == "cuequivariance_ops_torch":
                # On CPU-only build runners, host driver libcuda.so.1 is not mounted; verify dist + .so presence
                spec_obj = importlib.util.find_spec(mod_name)
                if spec_obj is None:
                    raise ImportError(f"spec not found for {mod_name}")
                note = "metadata+spec_ok(no_gpu_driver_at_build)"
            else:
                importlib.import_module(mod_name)
            if not ok:
                errors.append(f"{dist_name}: got {ver}, expected {mode}:{want}")
            results.append({"import": mod_name, "dist": dist_name, "version": ver, "ok": ok, "note": note})
        except Exception as e:
            errors.append(f"{mod_name} ({dist_name}): {e}")
            results.append({"import": mod_name, "dist": dist_name, "error": str(e), "ok": False})

    cublas = Path("/opt/boltz_cublas/nvidia/cublas/lib/libcublas.so.12")
    cublas_lt = Path("/opt/boltz_cublas/nvidia/cublas/lib/libcublasLt.so.12")
    assert cublas.is_file() and cublas_lt.is_file(), "Isolated cuBLAS 12.5.3.2 missing"
    sym_ok = "cublasGemmGroupedBatchedEx" in subprocess.check_output(["nm", "-D", str(cublas)], text=True)
    assert sym_ok, "cublasGemmGroupedBatchedEx symbol missing"

    report = {
        "python": py_ver,
        "packages_checked": len(results),
        "errors": errors,
        "libcublas_sha256": sha256_file(cublas),
        "libcublasLt_sha256": sha256_file(cublas_lt),
        "cublasGemmGroupedBatchedEx": sym_ok,
        "packages": results,
    }
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "packages"}, indent=2))
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
