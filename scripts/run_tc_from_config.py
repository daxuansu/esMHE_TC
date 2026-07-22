#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Dispatch TC-GNSS/INS runs according to ``filter.mode`` in the YAML config.

The individual KF and MHE runners remain the source of truth for their own
arguments.  This wrapper only chooses the runner from the config and forwards
all remaining command-line options unchanged.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import yaml


PROJECT_DIR = Path(__file__).resolve().parents[1]


KF_MODES = {"KF", "EKF", "TC_KF", "TC_EKF", "TC_GNSS_INS"}
MHE_MODES = {"MHE", "TC_MHE", "TC_MHE_CLOSED_LOOP"}


def _resolve_project_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def _load_mode(config_path: Path) -> str:
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    mode = str(cfg.get("filter", {}).get("mode", "TC_EKF")).strip().upper()
    if not mode:
        mode = "TC_EKF"
    return mode


def _runner_for_mode(mode: str) -> Path:
    if mode in KF_MODES:
        return PROJECT_DIR / "scripts" / "run_tc_kf_stage3.py"
    if mode in MHE_MODES:
        return PROJECT_DIR / "scripts" / "run_tc_mhe_closed_loop.py"
    valid = sorted(KF_MODES | MHE_MODES)
    raise SystemExit(f"Unsupported filter.mode='{mode}'. Valid modes: {', '.join(valid)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TC-GNSS/INS solver selected by config filter.mode.",
        add_help=True,
    )
    parser.add_argument("--config", default=str(PROJECT_DIR / "config" / "tc_gins.yaml"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected runner and forwarded command without executing it.",
    )
    args, passthrough = parser.parse_known_args()

    config_path = _resolve_project_path(args.config)
    mode = _load_mode(config_path)
    runner = _runner_for_mode(mode)
    cmd = [sys.executable, str(runner), "--config", str(config_path), *passthrough]

    print(f"[TC_DISPATCH] mode={mode}")
    print(f"[TC_DISPATCH] runner={runner}")
    if args.dry_run:
        print("[TC_DISPATCH] command=" + " ".join(cmd))
        return

    raise SystemExit(subprocess.run(cmd, cwd=str(PROJECT_DIR)).returncode)


if __name__ == "__main__":
    main()
