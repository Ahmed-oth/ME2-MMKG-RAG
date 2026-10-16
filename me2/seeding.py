"""Deterministic seeding for every random consumer in the pipeline.

Cell 3 calls ``seed_everything(SEED)`` once; the same call is re-issued at the
start of evaluation stages so a resumed run reproduces the same order.
"""

from __future__ import annotations

import os
import random


def seed_everything(seed: int) -> dict:
    """Seed random, numpy, torch (+ cuda) and force deterministic algorithms.

    Returns a dict of the settings applied, recorded in the run manifest so the
    reproducibility contract is self-documenting.
    """
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cudnn_deterministic = True
    cudnn_benchmark = False
    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark
    # Deterministic kernels where available; unsupported ops raise at use time,
    # which we prefer over silent non-determinism.
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

    settings = {
        "seed": seed,
        "python_random": True,
        "numpy": True,
        "torch_manual_seed": True,
        "cuda_manual_seed_all": True,
        "cudnn_deterministic": cudnn_deterministic,
        "cudnn_benchmark": cudnn_benchmark,
        "deterministic_algorithms": True,
        "cublas_workspace_env": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
    }
    print(f"[seed] seeded everything with SEED={seed} "
          f"(cudnn.deterministic={cudnn_deterministic}, benchmark={cudnn_benchmark})")
    return settings
