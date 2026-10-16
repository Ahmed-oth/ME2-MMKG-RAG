"""Downloads: Wikidata5M (HF), M^3-VQA (HF), E-VQA (GCS), InfoSeek (GCS).

Every download is
  * size-probed before transfer (printed to the log, per the README cost table),
  * cached on Drive (``data/``) so later sessions skip re-downloading,
  * checksummed where the source publishes a checksum (E-VQA KB sha256),
  * resumable for direct HTTP (Range requests) and HF snapshot downloads.

Notebook cell 4 executes these in order. Cell 4 is the ONLY cell doing IO on
the network; everything downstream reads from Drive.
"""

from __future__ import annotations

import os
import io
import csv
import json
import gzip
import time
import shutil
import hashlib
import zipfile
import urllib.request
import urllib.error
from typing import Dict, List, Optional, Iterable

from me2_config import (
    WIKIDATA5M_HF_REPO, WIKIDATA5M_FILES,
    M3VQA_HF_REPO,
    EVQA_CSVS, EVQA_KB_ZIP, EVQA_KB_ZIP_SHA256,
    INFOSEEK_FILES,
)

CHUNK = 1 << 20  # 1 MiB


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------
def _fmt_gb(n_bytes: int) -> str:
    return f"{n_bytes / 2**30:.2f} GB"


def probe_url_size(url: str) -> Optional[int]:
    """HEAD the URL and return Content-Length (None if unknown)."""
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get("Content-Length", 0)) or None
    except Exception:
        return None


def disk_free_gb(path: str) -> float:
    st = shutil.disk_usage(path)
    return st.free / 2**30


def size_probe(url: str, target_dir: str, label: str, min_free_gb: float = 5.0) -> None:
    """Print the remote size and abort early if local disk looks too small."""
    size = probe_url_size(url)
    size_s = _fmt_gb(size) if size else "unknown"
    free = disk_free_gb(target_dir)
    print(f"[download] {label}: {size_s} remote | {free:.1f} GB free at {target_dir}")
    if size and free < min(size, 8 * size / 2**30) and free < min_free_gb:
        raise RuntimeError(
            f"[download] not enough local disk for {label}: need ~{size_s}, "
            f"only {free:.1f} GB free. Runtime > Manage sessions, or clear /content."
        )


def http_download(url: str, dest: str, label: str = "", resume: bool = True) -> str:
    """Streaming GET with resume and progress; returns the destination path."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    start = os.path.getsize(tmp) if (resume and os.path.exists(tmp)) else 0
    headers = {"Range": f"bytes={start}-"} if start else {}
    req = urllib.request.Request(url, headers=headers)
    mode = "ab" if start else "wb"
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, mode) as f:
        total = int(r.headers.get("Content-Length", 0)) + start
        done = start
        while True:
            block = r.read(CHUNK)
            if not block:
                break
            f.write(block)
            done += len(block)
            if total and done % (100 * CHUNK) < CHUNK:
                pct = 100 * done / total
                rate = done / max(time.time() - t0, 1e-6) / 2**20
                print(f"\r[download] {label or os.path.basename(dest)}: "
                      f"{pct:5.1f}% ({done/2**30:.2f}/{total/2**30:.2f} GB, {rate:.1f} MB/s)",
                      end="", flush=True)
    print()
    os.replace(tmp, dest)
    return dest


def sha256_of(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _ensure_hf() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        raise RuntimeError("huggingface_hub missing; run notebook cell 2 first.")


def _assert_repo_files(repo_id: str, expected: List[str], repo_type: str = "dataset") -> List[str]:
    """Verify expected filenames exist in the repo before any download
    (audit #18); returns the ACTUAL matching names (may differ by casing/suffix
    and are used for the fetch). Raises with a helpful listing on mismatch."""
    _ensure_hf()
    from huggingface_hub import list_repo_files
    actual = list_repo_files(repo_id, repo_type=repo_type)
    basenames = {os.path.basename(f): f for f in actual}
    resolved, missing = [], []
    for fn in expected:
        full = basenames.get(fn)
        if full is None:
            # tolerate .gz variants
            for cand in (fn + ".gz",):
                if cand in basenames:
                    full = basenames[cand]
                    break
        (resolved if full else missing).append(full or fn)
    if missing:
        listing = "\n".join("  - " + a for a in actual[:40])
        raise RuntimeError(
            f"{repo_id} is missing expected files: {missing}\n"
            f"Actual top-level files:\n{listing}\n"
            "Update me2_config.WIKIDATA5M_FILES (or the source moved)."
        )
    return resolved


def hf_download(repo_id: str, filenames: List[str], dest_dir: str,
                repo_type: str = "dataset", label: str = "") -> List[str]:
    """Download specific files from a HF repo into dest_dir (cached, resumed)."""
    _ensure_hf()
    from huggingface_hub import hf_hub_download
    os.makedirs(dest_dir, exist_ok=True)
    out = []
    for fn in filenames:
        print(f"[download] HF {label or repo_id} :: {fn}")
        p = hf_hub_download(
            repo_id=repo_id, filename=fn, repo_type=repo_type,
            local_dir=dest_dir, force_download=False, resume_download=True,
        )
        out.append(p)
    return out


# ---------------------------------------------------------------------------
# O1 source: Wikidata5M
# ---------------------------------------------------------------------------
def download_wikidata5m(data_dir: str) -> Dict[str, str]:
    """Fetch the Wikidata5M raw files; return {name: local path}.

    Expected filenames are asserted against the repo listing first
    (audit #18) so a renamed/sharded mirror fails with a clear message
    instead of a mid-pipeline KeyError in cell 5.
    """
    resolved = _assert_repo_files(WIKIDATA5M_HF_REPO, WIKIDATA5M_FILES)
    files = hf_download(WIKIDATA5M_HF_REPO, resolved, data_dir,
                        repo_type="dataset", label="wikidata5m")
    out = {os.path.basename(p): p for p in files}
    for name, p in out.items():
        size = os.path.getsize(p)
        print(f"[download]   {name}: {_fmt_gb(size)}")
    return out


# ---------------------------------------------------------------------------
# O2 source: M^3-VQA benchmark (HF dataset with parquet configs)
# ---------------------------------------------------------------------------
def download_m3vqa(data_dir: str) -> Dict[str, List[str]]:
    """Download M^3-VQA parquet shards (questions, metadata) per config."""
    _ensure_hf()
    from huggingface_hub import list_repo_files, hf_hub_download
    files = list_repo_files(M3VQA_HF_REPO, repo_type="dataset")
    parquet = [f for f in files if f.endswith(".parquet")]
    if not parquet:
        raise RuntimeError(
            f"No parquet files found in {M3VQA_HF_REPO}; inspect the repo layout "
            "and extend download_m3vqa accordingly."
        )
    # group by top-level config dir (e.g. test/..., validation/...)
    grouped: Dict[str, List[str]] = {}
    for f in parquet:
        top = f.split("/")[0] if "/" in f else "data"
        grouped.setdefault(top, []).append(f)
    out: Dict[str, List[str]] = {}
    for cfg, fl in sorted(grouped.items()):
        print(f"[download] M3-VQA config '{cfg}': {len(fl)} parquet file(s)")
        paths = [hf_hub_download(M3VQA_HF_REPO, f, repo_type="dataset",
                                 local_dir=data_dir, force_download=False,
                                 resume_download=True) for f in fl]
        out[cfg] = paths
    return out


# ---------------------------------------------------------------------------
# O2 source: E-VQA controlled knowledge base (the M^3-VQA KB derivation base)
# ---------------------------------------------------------------------------
def download_evqa(data_dir: str) -> Dict[str, str]:
    """Fetch E-VQA CSVs + the encyclopedic KB zip (sha256-verified)."""
    out: Dict[str, str] = {}
    for split, url in EVQA_CSVS.items():
        dest = os.path.join(data_dir, f"evqa_{split}.csv")
        if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
            size_probe(url, data_dir, f"E-VQA {split}.csv")
            http_download(url, dest, label=f"evqa_{split}.csv")
        out[split] = dest

    zip_dest = os.path.join(data_dir, "encyclopedic_kb_wiki.zip")
    if not os.path.exists(zip_dest):
        size_probe(EVQA_KB_ZIP, data_dir, "encyclopedic_kb_wiki.zip")
        http_download(EVQA_KB_ZIP, zip_dest, label="encyclopedic_kb_wiki.zip")
    sha = sha256_of(zip_dest)
    if sha != EVQA_KB_ZIP_SHA256:
        raise RuntimeError(
            f"E-VQA KB zip checksum mismatch:\n  got      {sha}\n"
            f"  expected {EVQA_KB_ZIP_SHA256}\nRe-download the file."
        )
    print(f"[download] E-VQA KB zip sha256 OK")
    # unzip once; keep the json for the kb_loader
    json_path = os.path.join(data_dir, "encyclopedic_kb_wiki.json")
    if not os.path.exists(json_path):
        with zipfile.ZipFile(zip_dest) as z:
            names = z.namelist()
            member = names[0] if len(names) == 1 else "encyclopedic_kb_wiki.json"
            with z.open(member) as src, open(json_path, "wb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
        print(f"[download] unzipped KB -> {json_path} ({_fmt_gb(os.path.getsize(json_path))})")
    out["kb_json"] = json_path
    return out


# ---------------------------------------------------------------------------
# Legacy benchmark: InfoSeek (GCS direct links)
# ---------------------------------------------------------------------------
def download_infoseek(data_dir: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for split, url in INFOSEEK_FILES.items():
        dest = os.path.join(data_dir, f"infoseek_{split}.jsonl")
        if not (os.path.exists(dest) and os.path.getsize(dest) > 0):
            size_probe(url, data_dir, f"InfoSeek {split}")
            http_download(url, dest, label=f"infoseek_{split}.jsonl")
        out[split] = dest
    return out


# ---------------------------------------------------------------------------
# EGTR checkpoint (Google Drive, official release)
# ---------------------------------------------------------------------------
def download_egtr_checkpoint(models_dir: str) -> str:
    """Fetch the official EGTR Visual Genome checkpoint via gdown."""
    import gdown
    from me2_config import EGTR_VG_CKPT_GDRIVE_ID
    dest = os.path.join(models_dir, "egtr_vg_checkpoint.pth")
    if os.path.exists(dest) and os.path.getsize(dest) > 1e6:
        print(f"[download] EGTR checkpoint cached: {dest}")
        return dest
    os.makedirs(models_dir, exist_ok=True)
    gdown.download(id=EGTR_VG_CKPT_GDRIVE_ID, output=dest, quiet=False)
    if not os.path.exists(dest) or os.path.getsize(dest) < 1e6:
        raise RuntimeError(
            "EGTR checkpoint download failed (Google Drive quota or id changed). "
            "Download it manually from the naver-ai/egtr README and place it at "
            f"{dest}, then re-run."
        )
    print(f"[download] EGTR checkpoint: {dest} ({_fmt_gb(os.path.getsize(dest))})")
    return dest


# ---------------------------------------------------------------------------
# executed by notebook cell 4
# ---------------------------------------------------------------------------
def run_all(paths: Dict[str, str]) -> Dict[str, object]:
    """Download everything; print a summary table. Idempotent on Drive caches."""
    print("=" * 72)
    print("CELL 4 — dataset downloads (Wikidata5M / M3-VQA / E-VQA / InfoSeek)")
    print("=" * 72)
    data_dir = paths["data"]
    out: Dict[str, object] = {}
    out["wikidata5m"] = download_wikidata5m(data_dir)
    out["m3vqa"] = download_m3vqa(data_dir)
    out["evqa"] = download_evqa(data_dir)
    out["infoseek"] = download_infoseek(data_dir)
    print("[download] all datasets present on Drive.")
    return out
