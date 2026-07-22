#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Run Tokyo Shinjuku EKF ablations and collect a compact CSV summary."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]


CASES = {
    "baseline_current": {
        "description": "cpp frontend, strong Doppler, tight initial velocity, min elevation weight 15 deg",
        "doppler_cov_scale": 25.0,
        "init_velocity_std_mps": None,
        "pr_min_elevation_deg": 15.0,
    },
    "relax_doppler_update": {
        "description": "only relax Doppler update weight to old-like effective sigma about 5 m/s",
        "doppler_cov_scale": 2500.0,
        "init_velocity_std_mps": None,
        "pr_min_elevation_deg": 15.0,
    },
    "relax_initial_velocity": {
        "description": "only relax initial velocity covariance to 5 m/s",
        "doppler_cov_scale": 25.0,
        "init_velocity_std_mps": 5.0,
        "pr_min_elevation_deg": 15.0,
    },
    "pr_min_el_5": {
        "description": "only change pseudorange elevation weight floor from 15 deg to 5 deg",
        "doppler_cov_scale": 25.0,
        "init_velocity_std_mps": None,
        "pr_min_elevation_deg": 5.0,
    },
    "combined_old_buffer": {
        "description": "relax Doppler update, relax initial velocity, and use 5 deg elevation floor",
        "doppler_cov_scale": 2500.0,
        "init_velocity_std_mps": 5.0,
        "pr_min_elevation_deg": 5.0,
    },
}


SUMMARY_KEYS = [
    "epochs_loaded",
    "epochs_updated",
    "epochs_failed_update",
    "doppler_epochs_updated",
    "kf_err_h_rmse",
    "kf_err_3d_rmse",
    "kf_vel_err_h_rmse",
    "kf_vel_err_3d_rmse",
    "kf_err_h_mean",
    "kf_err_3d_mean",
    "kf_err_3d_max",
    "prefit_rms_mean",
    "postfit_rms_mean",
    "doppler_prefit_rms_mean",
    "doppler_postfit_rms_mean",
    "initial_velocity_source",
    "initial_velocity_std_mps",
    "gyro_bias_dph",
    "acc_bias_mps2",
]


def _parse_summary(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _base_command(case_dir: Path, case: dict, max_epochs: int | None) -> list[str]:
    cmd = [
        sys.executable,
        str(PROJECT_DIR / "scripts" / "run_tc_kf_stage3.py"),
        "--config",
        str(PROJECT_DIR / "config" / "tc_gins_tokyo_shinjuku.yaml"),
        "--out-dir",
        str(case_dir),
        "--systems",
        "G",
        "C",
        "--pr-use-paper-weight",
        "--pr-use-paper-covariance",
        "--pr-use-cn0-elevation-weight",
        "--pr-sigma-scale",
        "1.0",
        "--pr-base-sigma-m",
        "5.0",
        "--pr-min-elevation-deg",
        str(case["pr_min_elevation_deg"]),
        "--pr-reference-cn0-dbhz",
        "45.0",
        "--pr-min-cn0-dbhz",
        "20.0",
        "--pr-max-cn0-sigma-scale",
        "10.0",
        "--pr-paper-weight-f",
        "10.0",
        "--pr-paper-weight-t",
        "45.0",
        "--pr-paper-weight-a",
        "30.0",
        "--pr-paper-weight-slope",
        "32.0",
        "--pr-use-residual-adaptive-weight",
        "--pr-residual-adaptive-threshold-sigma",
        "3.0",
        "--gnss-min-elevation-deg",
        "0.0",
        "--gnss-postfit-reject-m",
        "0.0",
        "--gnss-qc-iterations",
        "2",
        "--imu-time-tolerance",
        "0.002",
        "--max-ref-dt",
        "0.51",
        "--init-align-duration-s",
        "5.0",
        "--init-yaw-speed-threshold-mps",
        "1.0",
        "--init-static-yaw-std-deg",
        "90.0",
        "--init-moving-yaw-std-deg",
        "10.0",
        "--init-roll-pitch-std-deg",
        "5.0",
        "--init-fallback-velocity-std-mps",
        "3.0",
        "--initial-position-std-m",
        "30.0",
        "--initial-clock-std-m",
        "1000000.0",
        "--clock-bias-rw-m-sqrt-s",
        "0.0",
        "--doppler-cov-scale",
        str(case["doppler_cov_scale"]),
        "--doppler-max-res-norm",
        "10.0",
        "--no-progress",
    ]
    if case["init_velocity_std_mps"] is not None:
        cmd.extend(["--init-velocity-std-mps", str(case["init_velocity_std_mps"])])
    if max_epochs is not None:
        cmd.extend(["--max-epochs", str(int(max_epochs))])
    return cmd


def _write_summary(rows: list[dict[str, str]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "case",
        "description",
        "exit_code",
        "wall_time_s",
        "doppler_cov_scale",
        "init_velocity_std_mps",
        "pr_min_elevation_deg",
        "summary_path",
    ] + SUMMARY_KEYS
    path = out_dir / "ablation_summary.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})

    metric_path = out_dir / "ablation_summary_by_metric.csv"
    cases = [row["case"] for row in rows]
    metrics = [
        "doppler_cov_scale",
        "init_velocity_std_mps",
        "pr_min_elevation_deg",
        "exit_code",
        "wall_time_s",
    ] + SUMMARY_KEYS
    with metric_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric"] + cases)
        for metric in metrics:
            writer.writerow([metric] + [row.get(metric, "") for row in rows])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "outputs" / "tokyo_shinjuku_ekf_ablation")
    parser.add_argument("--cases", nargs="+", choices=list(CASES.keys()), default=list(CASES.keys()))
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    args = parser.parse_args()

    rows: list[dict[str, str]] = []
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    for case_name in args.cases:
        case = CASES[case_name]
        case_dir = args.out_dir / case_name
        case_dir.mkdir(parents=True, exist_ok=True)
        summary_path = case_dir / "tc_kf_stage3_summary.txt"
        log_path = log_dir / f"{case_name}.log"
        exit_code = 0
        elapsed = 0.0
        if args.reuse_existing and summary_path.exists():
            log_path.write_text("[REUSED_EXISTING]\n", encoding="utf-8")
        else:
            cmd = _base_command(case_dir, case, args.max_epochs)
            start = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as log:
                log.write("[COMMAND] " + " ".join(cmd) + "\n\n")
                log.flush()
                proc = subprocess.run(
                    cmd,
                    cwd=str(PROJECT_DIR),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
                exit_code = proc.returncode
            elapsed = time.perf_counter() - start

        parsed = _parse_summary(summary_path)
        row = {
            "case": case_name,
            "description": case["description"],
            "exit_code": str(exit_code),
            "wall_time_s": f"{elapsed:.6f}",
            "doppler_cov_scale": str(case["doppler_cov_scale"]),
            "init_velocity_std_mps": "" if case["init_velocity_std_mps"] is None else str(case["init_velocity_std_mps"]),
            "pr_min_elevation_deg": str(case["pr_min_elevation_deg"]),
            "summary_path": str(summary_path),
        }
        for key in SUMMARY_KEYS:
            row[key] = parsed.get(key, "")
        rows.append(row)
        _write_summary(rows, args.out_dir)
        print(
            f"[ABLATION] {case_name} exit={exit_code} "
            f"h_rmse={row.get('kf_err_h_rmse', '')} 3d_rmse={row.get('kf_err_3d_rmse', '')} "
            f"log={log_path}"
        )

    _write_summary(rows, args.out_dir)
    print(f"[ABLATION] summary={args.out_dir / 'ablation_summary.csv'}")
    print(f"[ABLATION] summary_by_metric={args.out_dir / 'ablation_summary_by_metric.csv'}")


if __name__ == "__main__":
    main()
