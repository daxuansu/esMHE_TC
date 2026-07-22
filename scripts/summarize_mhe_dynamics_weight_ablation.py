#!/usr/bin/env python3
"""Summarize the fixed-vs-Q_acc MHE dynamics-weight ablation."""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


DATASETS = ("HK2019", "HK2020", "Tokyo_Odaiba", "Tokyo_Shinjuku")
MODES = ("fixed", "q_acc_ins")
RESIDUAL_RE = re.compile(
    r"^(prior|dynamics|doppler|pseudorange):.*?"
    r"avg_cost=([^,]+), avg_share_pct=([^,]+), "
    r"avg_weighted_rms=([^,]+), avg_raw_rms=([^,]+)$"
)


def _as_number(value: str):
    value = value.split("#", 1)[0].strip()
    if value.lower() == "nan":
        return math.nan
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _read_summary(path: Path) -> dict:
    values: dict[str, object] = {}
    residuals: dict[str, dict[str, float]] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        match = RESIDUAL_RE.match(line)
        if match:
            residuals[match.group(1)] = {
                "cost": float(match.group(2)),
                "share_pct": float(match.group(3)),
                "weighted_rms": float(match.group(4)),
                "raw_rms": float(match.group(5)),
            }
            continue
        if "=" in line and not line.startswith("["):
            key, value = line.split("=", 1)
            values[key.strip()] = _as_number(value)
    values["residuals"] = residuals
    return values


def _read_wall_time(path: Path) -> float:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("metric") == "wall_time_s":
                return float(row["MHE"])
    raise ValueError(f"wall_time_s not found in {path}")


def _percent_change(new: float, old: float) -> float:
    if not math.isfinite(old) or old == 0.0:
        return math.nan
    return 100.0 * (new - old) / old


def _load_case(root: Path, mode: str, dataset: str) -> dict:
    case_dir = root / mode / dataset
    summary_path = case_dir / "MHE" / "tc_mhe_closed_loop_summary.txt"
    runtime_path = case_dir / "runtime_compare.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(summary_path)
    if not runtime_path.is_file():
        raise FileNotFoundError(runtime_path)
    values = _read_summary(summary_path)
    values["wall_time_s"] = _read_wall_time(runtime_path)
    return values


def _metric(values: dict, key: str) -> float:
    return float(values[key])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/tc_mhe_dynamics_weight_ablation"),
        help="Ablation root containing fixed/ and q_acc_ins/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (default: <root>/dynamics_weight_ablation_summary.csv).",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    output = (args.output or root / "dynamics_weight_ablation_summary.csv").resolve()
    rows = []
    for dataset in DATASETS:
        fixed = _load_case(root, MODES[0], dataset)
        qacc = _load_case(root, MODES[1], dataset)
        fixed_res = fixed["residuals"]
        qacc_res = qacc["residuals"]

        row = {
            "dataset": dataset,
            "epochs": int(fixed["gnss_epochs_requested"]),
            "window_size": int(fixed["window_size"]),
            "fixed_solved_windows": int(fixed["solved_windows"]),
            "q_acc_solved_windows": int(qacc["solved_windows"]),
            "fixed_failed_windows": int(fixed["failed_windows"]),
            "q_acc_failed_windows": int(qacc["failed_windows"]),
        }
        comparisons = {
            "horizontal_rmse_m": "mhe_err_h_rmse",
            "position_3d_rmse_m": "mhe_err_3d_rmse",
            "velocity_3d_rmse_mps": "mhe_vel_err_3d_rmse",
            "wall_time_s": "wall_time_s",
        }
        for label, key in comparisons.items():
            fixed_value = _metric(fixed, key)
            qacc_value = _metric(qacc, key)
            row[f"fixed_{label}"] = fixed_value
            row[f"q_acc_{label}"] = qacc_value
            row[f"q_acc_change_{label}_pct"] = _percent_change(qacc_value, fixed_value)

        for residual_name in ("prior", "dynamics", "doppler", "pseudorange"):
            for metric in ("cost", "share_pct", "weighted_rms", "raw_rms"):
                row[f"fixed_{residual_name}_{metric}"] = fixed_res[residual_name][metric]
                row[f"q_acc_{residual_name}_{metric}"] = qacc_res[residual_name][metric]

        row.update(
            {
                "q_acc_edge_count": int(qacc["mhe_q_acc_ins_edge_count"]),
                "q_acc_fallback_edge_count": int(qacc["mhe_q_acc_ins_fallback_edge_count"]),
                "q_acc_floored_eigenvalue_count": int(
                    qacc["mhe_q_acc_ins_floored_eigenvalue_count"]
                ),
                "q_acc_condition_mean": float(qacc["mhe_q_acc_ins_condition_mean"]),
                "q_acc_condition_max": float(qacc["mhe_q_acc_ins_condition_max"]),
            }
        )
        rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[MHE_DYNAMICS_ABLATION] wrote {output}")


if __name__ == "__main__":
    main()
