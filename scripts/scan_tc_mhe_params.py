# -*- coding: utf-8 -*-

"""Scan tightly-coupled MHE parameters per dataset.

The scanner keeps the GNSS frontend and EKF baseline fixed, then varies only
MHE-specific parameters.  Results are written after every case so long scans can
be resumed safely.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
SCRIPT_DIR = PROJECT_DIR / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_tc_four_dataset_compare import (  # noqa: E402
    _append_cli_options,
    _configured_datasets,
    _extract_metrics,
    _format_metric_value,
    _load_yaml,
    _max_ref_dt,
    _method_options,
    _parse_summary,
    _project_path,
    _run,
)


DEFAULT_GRID = {
    "window_size": [5, 10, 15],
    "max_nfev": [20],
    "mhe_motion_position_std_m": [0.1, 0.3, 0.5, 1.0],
    "mhe_motion_velocity_std_mps": [0.05, 0.15, 0.3],
    "doppler_between_sigma_mps": [0.2, 0.5, 1.0],
}


METRIC_KEYS = [
    "pos_h_rmse_m",
    "pos_h_mean_m",
    "pos_3d_rmse_m",
    "pos_3d_mean_m",
    "vel_h_rmse_mps",
    "vel_h_mean_mps",
    "vel_3d_rmse_mps",
    "vel_3d_mean_mps",
]


def _float_or_nan(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _safe_ratio(num, den) -> float:
    num = _float_or_nan(num)
    den = _float_or_nan(den)
    if not np.isfinite(num) or not np.isfinite(den) or abs(den) < 1.0e-12:
        return math.inf
    return float(num / den)


def _as_float_list(values, default):
    if values is None:
        return list(default)
    return [float(v) for v in values]


def _as_int_list(values, default):
    if values is None:
        return list(default)
    return [int(v) for v in values]


def _candidate_grid(args) -> list[dict]:
    grid = {
        "window_size": _as_int_list(args.window_size, DEFAULT_GRID["window_size"]),
        "max_nfev": _as_int_list(args.max_nfev_grid, DEFAULT_GRID["max_nfev"]),
        "mhe_motion_position_std_m": _as_float_list(
            args.motion_position_std_m, DEFAULT_GRID["mhe_motion_position_std_m"]
        ),
        "mhe_motion_velocity_std_mps": _as_float_list(
            args.motion_velocity_std_mps, DEFAULT_GRID["mhe_motion_velocity_std_mps"]
        ),
        "doppler_between_sigma_mps": _as_float_list(
            args.doppler_between_sigma_mps, DEFAULT_GRID["doppler_between_sigma_mps"]
        ),
    }
    keys = list(grid)
    candidates = []
    for values in itertools.product(*(grid[key] for key in keys)):
        candidates.append({key: value for key, value in zip(keys, values)})
    return candidates


def _build_command(runner: Path, cfg_path: Path, out_dir: Path, options: dict, max_epochs: int | None) -> list[str]:
    cmd = [sys.executable, str(runner), "--config", str(cfg_path), "--out-dir", str(out_dir), "--no-progress"]
    _append_cli_options(cmd, options)
    if max_epochs is not None:
        cmd.extend(["--max-epochs", str(int(max_epochs))])
    return cmd


def _nav_path(out_dir: Path, method: str) -> Path:
    if method == "EKF":
        return out_dir / "nav_tc_kf_stage3.csv"
    if method == "MHE":
        return out_dir / "tc_mhe_closed_loop_nav.csv"
    raise ValueError(method)


def _summary_path(out_dir: Path, method: str) -> Path:
    if method == "EKF":
        return out_dir / "tc_kf_stage3_summary.txt"
    if method == "MHE":
        return out_dir / "tc_mhe_closed_loop_summary.txt"
    raise ValueError(method)


def _run_or_reuse(
    method: str,
    cfg_path: Path,
    out_dir: Path,
    log_path: Path,
    options: dict,
    max_epochs: int | None,
    force: bool,
    dry_run: bool,
) -> tuple[str, float | str]:
    nav = _nav_path(out_dir, method)
    summary = _summary_path(out_dir, method)
    if not force and nav.exists() and summary.exists():
        return "existing", ""

    runner = PROJECT_DIR / "scripts" / ("run_tc_kf_stage3.py" if method == "EKF" else "run_tc_mhe_closed_loop.py")
    cmd = _build_command(runner, cfg_path, out_dir, options, max_epochs)
    if dry_run:
        print("[TC_MHE_SCAN][DRY_RUN] " + " ".join(cmd))
        return "dry_run", ""

    code, elapsed = _run(cmd, PROJECT_DIR, log_path)
    if code != 0:
        return "failed", elapsed
    return "success", elapsed


def _failure_penalty(ekf_metrics: dict, mhe_metrics: dict, mhe_summary: dict) -> tuple[float, int, int, int]:
    n_ekf = int(_float_or_nan(ekf_metrics.get("samples", 0)) or 0)
    n_mhe = int(_float_or_nan(mhe_metrics.get("samples", 0)) or 0)
    failed = int(_float_or_nan(mhe_summary.get("failed_windows", 0)) or 0)
    total = int(_float_or_nan(mhe_summary.get("gnss_epochs_requested", 0)) or 0)
    if total <= 0:
        solved = int(_float_or_nan(mhe_summary.get("solved_windows", n_mhe)) or n_mhe)
        total = max(solved + failed, n_mhe, 1)
    if n_ekf <= 0:
        sample_penalty = 1.0
    else:
        sample_penalty = abs(n_mhe - n_ekf) / float(n_ekf)
    penalty = 1.0 + 10.0 * failed / float(max(total, 1)) + 5.0 * sample_penalty
    return float(penalty), failed, total, n_mhe


def _score_case(ekf_metrics: dict, mhe_metrics: dict, mhe_summary: dict) -> dict:
    ratios = {
        "ratio_pos_h_rmse": _safe_ratio(mhe_metrics.get("pos_h_rmse_m"), ekf_metrics.get("pos_h_rmse_m")),
        "ratio_pos_h_mean": _safe_ratio(mhe_metrics.get("pos_h_mean_m"), ekf_metrics.get("pos_h_mean_m")),
        "ratio_pos_3d_rmse": _safe_ratio(mhe_metrics.get("pos_3d_rmse_m"), ekf_metrics.get("pos_3d_rmse_m")),
        "ratio_vel_h_rmse": _safe_ratio(mhe_metrics.get("vel_h_rmse_mps"), ekf_metrics.get("vel_h_rmse_mps")),
        "ratio_vel_3d_rmse": _safe_ratio(mhe_metrics.get("vel_3d_rmse_mps"), ekf_metrics.get("vel_3d_rmse_mps")),
    }
    p_fail, failed, total, n_mhe = _failure_penalty(ekf_metrics, mhe_metrics, mhe_summary)
    r_ph = ratios["ratio_pos_h_rmse"]
    r_ph_mean = ratios["ratio_pos_h_mean"]
    r_p3 = ratios["ratio_pos_3d_rmse"]
    r_vh = ratios["ratio_vel_h_rmse"]
    r_v3 = ratios["ratio_vel_3d_rmse"]
    n_ekf = int(_float_or_nan(ekf_metrics.get("samples", 0)) or 0)
    sample_diff = abs(n_mhe - n_ekf) / float(max(n_ekf, 1))
    fail_rate = failed / float(max(total, 1))

    score_main = 0.45 * r_ph + 0.20 * r_p3 + 0.20 * r_vh + 0.10 * r_v3 + 0.05 * p_fail
    score_horizontal = 0.70 * r_ph + 0.15 * r_vh + 0.10 * r_p3 + 0.05 * p_fail
    score_stable = score_main + 2.0 * fail_rate + sample_diff
    score_paper = 0.50 * r_ph + 0.30 * r_ph_mean + 0.10 * r_p3 + 0.10 * p_fail

    return {
        **ratios,
        "failure_penalty": p_fail,
        "failed_windows": failed,
        "gnss_epochs_requested": total,
        "mhe_samples": n_mhe,
        "ekf_samples": n_ekf,
        "score_main": float(score_main),
        "score_horizontal": float(score_horizontal),
        "score_stable": float(score_stable),
        "score_paper": float(score_paper),
    }


def _row_fieldnames() -> list[str]:
    return [
        "dataset",
        "case_id",
        "status",
        "wall_time_s",
        "window_size",
        "max_nfev",
        "mhe_motion_position_std_m",
        "mhe_motion_velocity_std_mps",
        "doppler_between_sigma_mps",
        *[f"ekf_{key}" for key in METRIC_KEYS],
        *[f"mhe_{key}" for key in METRIC_KEYS],
        "ekf_samples",
        "mhe_samples",
        "failed_windows",
        "gnss_epochs_requested",
        "ratio_pos_h_rmse",
        "ratio_pos_h_mean",
        "ratio_pos_3d_rmse",
        "ratio_vel_h_rmse",
        "ratio_vel_3d_rmse",
        "failure_penalty",
        "score_main",
        "score_horizontal",
        "score_stable",
        "score_paper",
        "nav_path",
        "summary_path",
        "log_path",
    ]


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _row_fieldnames()
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _format_metric_value(row.get(key, "")) for key in fieldnames})


def _load_existing_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [{str(k).strip(): v for k, v in row.items()} for row in csv.DictReader(f)]


def _write_best(path: Path, rows: list[dict]) -> None:
    score_names = ["score_main", "score_horizontal", "score_stable", "score_paper"]
    out = []
    valid = [row for row in rows if str(row.get("status", "")).lower() in ("success", "existing")]
    for score_name in score_names:
        candidates = [(float(row.get(score_name, math.inf)), row) for row in valid]
        candidates = [(score, row) for score, row in candidates if np.isfinite(score)]
        if not candidates:
            continue
        _, row = min(candidates, key=lambda item: item[0])
        out.append({"best_for": score_name, **row})
    if not out:
        return
    fieldnames = ["best_for", *_row_fieldnames()]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out:
            writer.writerow({key: _format_metric_value(row.get(key, "")) for key in fieldnames})


def _case_id(index: int) -> str:
    return f"case_{index:03d}"


def _case_already_recorded(rows: list[dict], case_id: str) -> bool:
    return any(str(row.get("case_id", "")) == case_id for row in rows)


def _metrics_row(dataset: str, case_id: str, status: str, wall_time, params: dict, ekf_metrics: dict, mhe_metrics: dict, scores: dict, nav: Path, summary: Path, log: Path) -> dict:
    row = {
        "dataset": dataset,
        "case_id": case_id,
        "status": status,
        "wall_time_s": wall_time,
        **params,
    }
    for key in METRIC_KEYS:
        row[f"ekf_{key}"] = ekf_metrics.get(key, math.nan)
        row[f"mhe_{key}"] = mhe_metrics.get(key, math.nan)
    row.update(scores)
    row.update({"nav_path": str(nav), "summary_path": str(summary), "log_path": str(log)})
    return row


def run_scan(args) -> None:
    exp_cfg_path = _project_path(args.config)
    exp_cfg = _load_yaml(exp_cfg_path)
    max_ref_dt = _max_ref_dt(exp_cfg)
    outdir = _project_path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    datasets = _configured_datasets(exp_cfg)
    if args.datasets:
        wanted = set(args.datasets)
        datasets = [(name, cfg) for name, cfg in datasets if name in wanted]
    if not datasets:
        raise RuntimeError("No datasets selected for scanning.")

    candidates = _candidate_grid(args)
    if args.max_cases is not None:
        candidates = candidates[: max(0, int(args.max_cases))]
    print(f"[TC_MHE_SCAN] datasets={','.join(name for name, _ in datasets)}")
    print(f"[TC_MHE_SCAN] candidate_count={len(candidates)}")
    print(f"[TC_MHE_SCAN] outdir={outdir}")

    all_best_rows = []
    for dataset, cfg_path in datasets:
        cfg_path = _project_path(cfg_path)
        dataset_dir = outdir / dataset
        logs_dir = dataset_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        scan_csv = dataset_dir / "scan_results.csv"
        best_csv = dataset_dir / "best_by_score.csv"

        ekf_out = dataset_dir / "EKF_baseline"
        ekf_log = logs_dir / f"{dataset}_EKF_baseline.log"
        ekf_status, ekf_elapsed = _run_or_reuse(
            "EKF",
            cfg_path,
            ekf_out,
            ekf_log,
            _method_options(exp_cfg, "EKF"),
            args.max_epochs,
            args.force_ekf,
            args.dry_run,
        )
        if ekf_status == "failed":
            raise RuntimeError(f"{dataset} EKF baseline failed, see {ekf_log}")
        if args.dry_run:
            continue

        ekf_nav = _nav_path(ekf_out, "EKF")
        ekf_summary = _summary_path(ekf_out, "EKF")
        ekf_metrics = _extract_metrics(dataset, "EKF", ekf_nav, ekf_summary, ekf_log, cfg_path, max_ref_dt)

        rows = [] if args.force else _load_existing_rows(scan_csv)
        if rows:
            print(f"[TC_MHE_SCAN] dataset={dataset} resume_rows={len(rows)}")

        for idx, params in enumerate(candidates, start=1):
            case_id = _case_id(idx)
            if not args.force and _case_already_recorded(rows, case_id):
                continue

            case_dir = dataset_dir / case_id
            mhe_out = case_dir / "MHE"
            log_path = logs_dir / f"{dataset}_{case_id}.log"
            params_path = case_dir / "params.json"
            case_dir.mkdir(parents=True, exist_ok=True)
            params_path.write_text(json.dumps(params, indent=2, sort_keys=True), encoding="utf-8")

            mhe_options = _method_options(exp_cfg, "MHE")
            mhe_options.update(params)
            status, elapsed = _run_or_reuse(
                "MHE",
                cfg_path,
                mhe_out,
                log_path,
                mhe_options,
                args.max_epochs,
                args.force_case,
                args.dry_run,
            )
            if status == "failed":
                print(f"[TC_MHE_SCAN][WARN] dataset={dataset} {case_id} failed, see {log_path}")
                if not args.continue_on_failure:
                    raise RuntimeError(f"{dataset} {case_id} failed, see {log_path}")
                mhe_metrics = {}
                scores = {key: math.inf for key in ["score_main", "score_horizontal", "score_stable", "score_paper"]}
            else:
                mhe_nav = _nav_path(mhe_out, "MHE")
                mhe_summary = _summary_path(mhe_out, "MHE")
                mhe_metrics = _extract_metrics(dataset, "MHE", mhe_nav, mhe_summary, log_path, cfg_path, max_ref_dt)
                scores = _score_case(ekf_metrics, mhe_metrics, _parse_summary(mhe_summary))

            row = _metrics_row(
                dataset,
                case_id,
                status,
                elapsed,
                params,
                ekf_metrics,
                mhe_metrics,
                scores,
                _nav_path(mhe_out, "MHE"),
                _summary_path(mhe_out, "MHE"),
                log_path,
            )
            rows.append(row)
            _write_rows(scan_csv, rows)
            _write_best(best_csv, rows)
            print(
                f"[TC_MHE_SCAN] dataset={dataset} {case_id}/{len(candidates):03d} "
                f"status={status} score_main={_format_metric_value(row.get('score_main', math.inf))}"
            )

        _write_rows(scan_csv, rows)
        _write_best(best_csv, rows)
        best_rows = _load_existing_rows(best_csv)
        all_best_rows.extend(best_rows)
        print(f"[TC_MHE_SCAN] dataset={dataset} results={scan_csv}")
        print(f"[TC_MHE_SCAN] dataset={dataset} best={best_csv}")

    if all_best_rows:
        all_best = outdir / "best_all_datasets.csv"
        fieldnames = list(all_best_rows[0].keys())
        with all_best.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_best_rows)
        print(f"[TC_MHE_SCAN] best_all={all_best}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan TC-MHE parameters with EKF-normalized scores.")
    parser.add_argument("--config", default=str(PROJECT_DIR / "config" / "tc_compare.yaml"))
    parser.add_argument("--outdir", default=str(PROJECT_DIR / "outputs" / "tc_mhe_param_scan"))
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--max-epochs", type=int, default=None, help="Optional short-run limit for both EKF and MHE.")
    parser.add_argument("--max-cases", type=int, default=None, help="Run only the first N grid cases.")
    parser.add_argument("--window-size", nargs="*", type=int, default=None)
    parser.add_argument("--max-nfev-grid", nargs="*", type=int, default=None)
    parser.add_argument("--motion-position-std-m", nargs="*", type=float, default=None)
    parser.add_argument("--motion-velocity-std-mps", nargs="*", type=float, default=None)
    parser.add_argument("--doppler-between-sigma-mps", nargs="*", type=float, default=None)
    parser.add_argument("--force", action="store_true", help="Ignore existing scan CSV rows and rebuild the dataset result list.")
    parser.add_argument("--force-ekf", action="store_true", help="Rerun EKF baseline even if outputs already exist.")
    parser.add_argument("--force-case", action="store_true", help="Rerun MHE case even if outputs already exist.")
    parser.add_argument("--continue-on-failure", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run_scan(args)


if __name__ == "__main__":
    main()
