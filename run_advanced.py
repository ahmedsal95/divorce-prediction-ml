#!/usr/bin/env python
"""
run_advanced.py
---------------
Runs every advanced analysis (statistics, calibration, survival, robustness, XAI, extra models, external replication) after main.py has produced
the tuned models and test predictions in outputs/.

    python run_advanced.py            # all modules
    python run_advanced.py stats xai  # selected modules

Outputs: outputs/advanced/{tables,figures,predictions,models}, logs in
outputs/advanced/logs. Each module runs in its own subprocess; the
FT-Transformer is kept apart from the gradient-boosting libraries because of
the torch/xgboost libomp conflict documented in src/tabnet_runner.py.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "outputs" / "advanced" / "logs"
MODULES = {
    "stats": "src.advanced.stats_tests",
    "calibration": "src.advanced.calibration",
    "survival": "src.advanced.survival",
    "ablation": "src.advanced.ablation_robustness",
    "xai": "src.advanced.xai",
    "new_models": "src.advanced.new_models",
    "ft_transformer": "src.advanced.ft_transformer_runner",
    "uci": "src.advanced.uci_replication",
}


def main(selected):
    LOGS.mkdir(parents=True, exist_ok=True)
    failed = []
    for key in selected:
        t0 = time.time()
        log = LOGS / f"{key}.log"
        print(f"==> {key} ({MODULES[key]}) ... ", end="", flush=True)
        with open(log, "w") as fh:
            rc = subprocess.run([sys.executable, "-m", MODULES[key]], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"{'ok' if rc == 0 else 'FAILED'} in {time.time() - t0:.0f}s (log: {log.relative_to(ROOT)})")
        if rc != 0:
            failed.append(key)
    if failed:
        sys.exit(f"Failed modules: {', '.join(failed)}")


if __name__ == "__main__":
    args = sys.argv[1:] or list(MODULES)
    unknown = [a for a in args if a not in MODULES]
    if unknown:
        sys.exit(f"Unknown module(s): {unknown}. Choose from {list(MODULES)}")
    main(args)
