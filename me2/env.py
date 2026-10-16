"""Environment bootstrap for Google Colab.

Cell 1 of the notebook. Responsibilities:
  - mount Google Drive (or a local fallback dir for smoke tests),
  - create the full Drive directory layout,
  - assert a GPU is present (A100 expected; hard-fails otherwise with guidance),
  - write ``environment_manifest.json`` (host, GPU, versions, config snapshot,
    model revision pins) so every run is self-describing,
  - resolve and pin Hugging Face model revisions at load time.
"""

from __future__ import annotations

import os
import json
import shutil
import socket
import platform
import importlib
import datetime
import subprocess
import sys
from typing import Dict, Any, Optional

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from me2_config import DRIVE_ROOT, DRIVE_DIRS, QWEN3_VL_MODEL, QWEN3_VL_REVISION, \
    JINA_CLIP_V2_MODEL, JINA_CLIP_V2_REVISION


class EnvironmentError_(RuntimeError):
    """Raised for unrecoverable environment problems (no GPU, no Drive...)."""


# ---------------------------------------------------------------------------
# Drive + directories
# ---------------------------------------------------------------------------
def mount_drive() -> str:
    """Mount Google Drive and return the resolved ME2 root.

    In SMOKE_TEST mode (env ``ME2_SMOKE=1``) Drive is skipped and a local
    ``/content/me2_smoke`` root is used so the pipeline can validate end to end
    on the free tier without consuming Drive quota.
    """
    smoke = os.environ.get("ME2_SMOKE", "0") == "1"
    if smoke:
        root = "/content/me2_smoke"
        os.environ["ME2_DRIVE_ROOT"] = root
        print("[env] SMOKE_TEST mode: using local root", root)
    else:
        from google.colab import drive  # type: ignore
        if not os.path.ismount("/content/drive"):
            print("[env] Mounting Google Drive ...")
            drive.mount("/content/drive")
        root = os.environ.get("ME2_DRIVE_ROOT", DRIVE_ROOT)
    os.makedirs(root, exist_ok=True)
    print(f"[env] ME2 root: {root}")
    return root


def ensure_directories(root: Optional[str] = None) -> Dict[str, str]:
    """Create every directory of the Drive layout; return {key: abs path}."""
    root = root or os.environ.get("ME2_DRIVE_ROOT", DRIVE_ROOT)
    paths = {k: os.path.join(root, rel) for k, rel in DRIVE_DIRS.items()}
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    return paths


def dirs() -> Dict[str, str]:
    """Convenience accessor after ensure_directories (creates if missing)."""
    return ensure_directories()


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------
def check_gpu(min_vram_gb: float = 12.0) -> Dict[str, Any]:
    """Assert a CUDA GPU is visible; return its properties.

    The notebook hard-fails here with actionable guidance when no GPU is
    detected (Runtime > Change runtime type > A100 for the full pipeline).
    """
    import torch
    info: Dict[str, Any] = {"torch_version": torch.__version__, "cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        bar = "=" * 66
        raise EnvironmentError_(
            "\n" + bar +
            "\nNO GPU DETECTED — the ME^2-MMKG-RAG pipeline cannot run on CPU."
            "\n  1. Runtime menu > Change runtime type > Hardware accelerator: GPU"
            "\n  2. Prefer an A100 (Colab Pro). Free T4: only SMOKE_TEST mode is viable."
            "\n" + bar
        )
    props = torch.cuda.get_device_properties(0)
    info["gpu_name"] = props.name
    info["gpu_total_mem_gb"] = round(props.total_memory / 2**30, 1)
    info["gpu_capability"] = f"{props.major}.{props.minor}"
    info["cuda_version"] = getattr(torch.version, "cuda", None)
    if info["gpu_total_mem_gb"] < min_vram_gb:
        print(
            f"[env][warn] GPU has {info['gpu_total_mem_gb']} GB (< {min_vram_gb} GB). "
            "Full-scale runs need an A100; consider SMOKE_TEST mode."
        )
    print(f"[env] GPU: {info['gpu_name']} ({info['gpu_total_mem_gb']} GB, CUDA {info['cuda_version']})")
    return info


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------
def _ram_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        return None


def _pip_freeze() -> str:
    try:
        return subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=120
        ).stdout
    except Exception as e:  # never block the run on this
        return f"<pip freeze failed: {e}>"


def resolve_model_revision(model_id: str, revision: str = "") -> str:
    """Resolve and return the pinned commit SHA of a HF model repo.

    Uses the HEAD ref; the SHA is recorded in the environment manifest so the
    exact weights behind every result are documented.
    """
    if revision:
        return revision
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(model_id)
        sha = getattr(info, "sha", "") or ""
        return sha or "unresolved"
    except Exception as e:
        print(f"[env][warn] could not resolve revision for {model_id}: {e}")
        return "unresolved"


def write_manifest(paths: Dict[str, str], gpu_info: Dict[str, Any],
                   extra: Optional[Dict[str, Any]] = None) -> str:
    """Write environment_manifest.json into the logs dir; return its path."""
    import torch
    import transformers

    manifest: Dict[str, Any] = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "host": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "cpus": os.cpu_count(),
            "ram_gb": _ram_gb(),
        },
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": importlib.import_module("numpy").__version__,
            "faiss": (lambda m: getattr(m, "__version__", "n/a"))(importlib.import_module("faiss")),
        },
        "gpu": gpu_info,
        "drive_root": os.environ.get("ME2_DRIVE_ROOT", DRIVE_ROOT),
        "paths": paths,
        "config": None,          # filled below
        "model_revisions": {
            "qwen3_vl": resolve_model_revision(QWEN3_VL_MODEL, QWEN3_VL_REVISION),
            "jina_clip_v2": resolve_model_revision(JINA_CLIP_V2_MODEL, JINA_CLIP_V2_REVISION),
        },
        "egtr": {"repo": "https://github.com/naver-ai/egtr", "pin": "main (2026-10-06)",
                 "checkpoint": "official VG checkpoint (Google Drive, id in me2_config)"},
        "extra": extra or {},
    }
    try:
        import me2_config as cfg
        manifest["config"] = cfg.snapshot()
    except Exception as e:
        manifest["config"] = f"<config snapshot failed: {e}>"
    out = os.path.join(paths["logs"], "environment_manifest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    # persist pip freeze alongside for byte-level provenance
    with open(os.path.join(paths["logs"], "pip_freeze.txt"), "w", encoding="utf-8") as f:
        f.write(_pip_freeze())
    print(f"[env] environment manifest -> {out}")
    return out


def stage_log(paths: Dict[str, str], stage: str, status: str, detail: str = "") -> str:
    """Append one line per stage to logs/stage_log.tsv (run ledger)."""
    line = "\t".join([
        datetime.datetime.now(datetime.timezone.utc).isoformat(),
        stage, status, detail.replace("\t", " ").replace("\n", " ")[:400],
    ]) + "\n"
    p = os.path.join(paths["logs"], "stage_log.tsv")
    with open(p, "a", encoding="utf-8") as f:
        f.write(line)
    return p


def free_disk_gb(path: str = "/content") -> float:
    st = shutil.disk_usage(path)
    return round(st.free / 2**30, 1)


def bootstrap(min_vram_gb: float = 12.0) -> Dict[str, Any]:
    """One-call bootstrap used by notebook cell 1: mount + dirs + GPU + manifest."""
    root = mount_drive()
    paths = ensure_directories(root)
    gpu = check_gpu(min_vram_gb)
    manifest_path = write_manifest(paths, gpu)
    stage_log(paths, "bootstrap", "ok", f"root={root}")
    return {"root": root, "paths": paths, "gpu": gpu, "manifest": manifest_path}
