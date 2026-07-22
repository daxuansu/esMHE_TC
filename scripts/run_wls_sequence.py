#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Run sequence-level GPS+BDS pseudorange WLS validation.

This script validates the tightly-coupled GNSS frontend before EKF/MHE is
rebuilt.  It consumes the RTKLIB/pyrtklib preprocessed satellite observations
and compares the single-epoch WLS trajectory against the reference trajectory.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from bisect import bisect_left

import numpy as np
import yaml


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common.earth import Earth  # noqa: E402
from gnss.measurement import build_preprocessed_tc_measurements  # noqa: E402
from gnss.wls import solve_dual_clock_preprocessed_wls  # noqa: E402


def _resolve_project_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(PROJECT_DIR, path))


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_reference(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = {str(k).strip(): v for k, v in row.items()}
            try:
                tow = float(row["GPS TOW (s)"])
                blh = np.array(
                    [
                        math.radians(float(row["Latitude (deg)"])),
                        math.radians(float(row["Longitude (deg)"])),
                        float(row["Altitude (m)"]),
                    ],
                    dtype=float,
                )
                rows.append(
                    {
                        "tow": tow,
                        "blh": blh,
                        "ecef": Earth.blh2ecef(blh),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    rows.sort(key=lambda item: item["tow"])
    return rows


def _nearest_reference(ref_rows: list[dict], tow: float, max_dt: float):
    if not ref_rows:
        return None, np.inf
    tows = [row["tow"] for row in ref_rows]
    idx = bisect_left(tows, tow)
    candidates = []
    if idx < len(ref_rows):
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)
    best_idx = min(candidates, key=lambda i: abs(ref_rows[i]["tow"] - tow))
    dt = abs(ref_rows[best_idx]["tow"] - tow)
    if dt > max_dt:
        return None, dt
    return ref_rows[best_idx], dt


def _ecef_to_blh_deg_m(xyz: np.ndarray) -> tuple[float, float, float]:
    blh = Earth.ecef2blh(np.asarray(xyz, dtype=float).reshape(3))
    return math.degrees(blh[0]), math.degrees(blh[1]), float(blh[2])


def _rms(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.sqrt(np.mean(arr * arr)))


def _mean(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


def _max_abs(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.max(np.abs(arr)))


def _write_csv(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_wls_sequence(args):
    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    gnss_cfg = cfg.get("gnss", {})

    gnss_raw_path = _resolve_project_path(args.gnss_raw or data_cfg["gnss_raw_path"])
    doppler_path = _resolve_project_path(args.doppler or data_cfg.get("doppler_path", ""))
    truth_path = _resolve_project_path(args.truth or data_cfg["truth_path"])
    out_dir = _resolve_project_path(args.out_dir or os.path.join(data_cfg.get("output_dir", "./outputs"), "wls_sequence"))
    systems = tuple(args.systems or gnss_cfg.get("systems", ("G", "C")))

    measurements = build_preprocessed_tc_measurements(
        gnss_raw_path,
        doppler_path=doppler_path if os.path.exists(doppler_path) else None,
        systems=systems,
    )
    ref_rows = _load_reference(truth_path)
    if not measurements:
        raise RuntimeError(f"No GNSS measurements loaded from {gnss_raw_path}")
    if not ref_rows:
        raise RuntimeError(f"No reference rows loaded from {truth_path}")

    if args.init == "reference_first":
        initial_xyz = ref_rows[0]["ecef"].copy()
    elif args.init == "zero":
        initial_xyz = np.zeros(3, dtype=float)
    else:
        init_blh_deg = cfg.get("initial_state", {}).get("position_blh_deg_m")
        if init_blh_deg is None:
            initial_xyz = ref_rows[0]["ecef"].copy()
        else:
            initial_xyz = Earth.blh2ecef(
                np.array(
                    [
                        math.radians(float(init_blh_deg[0])),
                        math.radians(float(init_blh_deg[1])),
                        float(init_blh_deg[2]),
                    ],
                    dtype=float,
                )
            )

    ref_start = float(ref_rows[0]["tow"])
    ref_end = float(ref_rows[-1]["tow"])
    effective_start_tow = ref_start if args.start_tow is None else args.start_tow
    effective_end_tow = ref_end if args.end_tow is None else args.end_tow

    nav_rows = []
    residual_rows = []
    failed_epochs = 0
    no_ref_epochs = 0

    last_xyz = initial_xyz.copy()
    for meas in measurements:
        if meas.tow < effective_start_tow:
            continue
        if meas.tow > effective_end_tow:
            continue

        init_xyz = last_xyz if args.chain_initial else initial_xyz
        sol = solve_dual_clock_preprocessed_wls(
            meas,
            init_xyz,
            min_std=args.min_std,
            base_std=args.base_std,
            max_iter=args.max_iter,
            tol=args.tol,
        )
        if sol is None:
            failed_epochs += 1
            continue

        ref, ref_dt = _nearest_reference(ref_rows, meas.tow, args.max_ref_dt)
        if ref is None:
            no_ref_epochs += 1
            continue

        last_xyz = sol["xyz"].copy()
        est_blh_deg = _ecef_to_blh_deg_m(sol["xyz"])
        err_ned = Earth.global2local(ref["blh"], Earth.ecef2blh(sol["xyz"]))
        err_h = float(np.linalg.norm(err_ned[:2]))
        err_3d = float(np.linalg.norm(err_ned))

        nav_rows.append(
            {
                "tow": f"{meas.tow:.3f}",
                "ref_dt_s": f"{ref_dt:.6f}",
                "lat_deg": f"{est_blh_deg[0]:.12f}",
                "lon_deg": f"{est_blh_deg[1]:.12f}",
                "height_m": f"{est_blh_deg[2]:.6f}",
                "x_ecef_m": f"{sol['xyz'][0]:.6f}",
                "y_ecef_m": f"{sol['xyz'][1]:.6f}",
                "z_ecef_m": f"{sol['xyz'][2]:.6f}",
                "err_n_m": f"{err_ned[0]:.6f}",
                "err_e_m": f"{err_ned[1]:.6f}",
                "err_d_m": f"{err_ned[2]:.6f}",
                "err_h_m": f"{err_h:.6f}",
                "err_3d_m": f"{err_3d:.6f}",
                "clock_gps_m": f"{sol['clock_gps_m']:.6f}",
                "clock_bds_m": f"{sol['clock_bds_m']:.6f}",
                "num_sats": int(sol["num_sats"]),
                "num_gps": int(sol["num_gps"]),
                "num_bds": int(sol["num_bds"]),
                "iterations": int(sol["iterations"]),
                "last_dx_norm_m": f"{sol['last_dx_norm_m']:.6e}",
                "postfit_rms_m": f"{sol['postfit_rms_m']:.6f}",
                "postfit_max_abs_m": f"{sol['postfit_max_abs_m']:.6f}",
                "normal_cond": f"{sol['normal_cond']:.6e}",
            }
        )

        # Recompute compact postfit residual rows for satellite-level diagnosis.
        for obs in meas.observations:
            if obs.sys not in systems:
                continue
            pred = np.linalg.norm(sol["xyz"] - obs.sat_xyz)
            clock = sol["clock_gps_m"] if obs.sys in ("G", "GPS") else sol["clock_bds_m"]
            # Keep the same Sagnac convention as gnss.residual through WLS postfit value.
            # The detailed model is already used by solve_dual_clock_preprocessed_wls;
            # this table is for coarse outlier inspection.
            residual_rows.append(
                {
                    "tow": f"{meas.tow:.3f}",
                    "sys": obs.sys,
                    "prn": obs.prn,
                    "sat": obs.sat,
                    "pseudorange_corr_m": f"{obs.pseudorange:.6f}",
                    "geometric_plus_clock_m": f"{pred + clock:.6f}",
                    "coarse_residual_m": f"{obs.pseudorange - (pred + clock):.6f}",
                    "elevation_deg": f"{obs.elevation_deg:.6f}",
                    "snr_dbhz": f"{obs.snr:.6f}",
                    "gogps_weight": f"{obs.gogps_weight:.6e}",
                }
            )

    if not nav_rows:
        raise RuntimeError("WLS produced no epochs with reference alignment")

    nav_path = os.path.join(out_dir, "nav_wls.csv")
    metrics_path = os.path.join(out_dir, "wls_metrics.csv")
    residual_path = os.path.join(out_dir, "satellite_residuals.csv")
    summary_path = os.path.join(out_dir, "wls_summary.txt")

    nav_fields = [
        "tow",
        "ref_dt_s",
        "lat_deg",
        "lon_deg",
        "height_m",
        "x_ecef_m",
        "y_ecef_m",
        "z_ecef_m",
        "err_n_m",
        "err_e_m",
        "err_d_m",
        "err_h_m",
        "err_3d_m",
        "clock_gps_m",
        "clock_bds_m",
        "num_sats",
        "num_gps",
        "num_bds",
        "iterations",
        "last_dx_norm_m",
        "postfit_rms_m",
        "postfit_max_abs_m",
        "normal_cond",
    ]
    _write_csv(nav_path, nav_rows, nav_fields)
    if residual_rows:
        _write_csv(
            residual_path,
            residual_rows,
            [
                "tow",
                "sys",
                "prn",
                "sat",
                "pseudorange_corr_m",
                "geometric_plus_clock_m",
                "coarse_residual_m",
                "elevation_deg",
                "snr_dbhz",
                "gogps_weight",
            ],
        )

    numeric = {key: np.asarray([float(row[key]) for row in nav_rows], dtype=float) for key in nav_fields if key not in ("tow",)}
    metric_rows = [
        {"metric": "epochs_loaded", "value": len(measurements), "unit": "epoch"},
        {"metric": "epochs_solved", "value": len(nav_rows), "unit": "epoch"},
        {"metric": "epochs_failed_wls", "value": failed_epochs, "unit": "epoch"},
        {"metric": "epochs_without_reference", "value": no_ref_epochs, "unit": "epoch"},
        {"metric": "err_n_rmse", "value": _rms(numeric["err_n_m"]), "unit": "m"},
        {"metric": "err_e_rmse", "value": _rms(numeric["err_e_m"]), "unit": "m"},
        {"metric": "err_d_rmse", "value": _rms(numeric["err_d_m"]), "unit": "m"},
        {"metric": "err_h_rmse", "value": _rms(numeric["err_h_m"]), "unit": "m"},
        {"metric": "err_3d_rmse", "value": _rms(numeric["err_3d_m"]), "unit": "m"},
        {"metric": "err_h_mean", "value": _mean(numeric["err_h_m"]), "unit": "m"},
        {"metric": "err_3d_mean", "value": _mean(numeric["err_3d_m"]), "unit": "m"},
        {"metric": "err_h_max", "value": _max_abs(numeric["err_h_m"]), "unit": "m"},
        {"metric": "err_3d_max", "value": _max_abs(numeric["err_3d_m"]), "unit": "m"},
        {"metric": "num_sats_mean", "value": _mean(numeric["num_sats"]), "unit": "sat"},
        {"metric": "num_gps_mean", "value": _mean(numeric["num_gps"]), "unit": "sat"},
        {"metric": "num_bds_mean", "value": _mean(numeric["num_bds"]), "unit": "sat"},
        {"metric": "postfit_rms_mean", "value": _mean(numeric["postfit_rms_m"]), "unit": "m"},
        {"metric": "postfit_max_abs_max", "value": _max_abs(numeric["postfit_max_abs_m"]), "unit": "m"},
    ]
    _write_csv(metrics_path, metric_rows, ["metric", "value", "unit"])

    lines = [
        "[WLS_SEQUENCE]",
        f"gnss_raw_path={gnss_raw_path}",
        f"doppler_path={doppler_path}",
        f"truth_path={truth_path}",
        f"systems={','.join(systems)}",
        f"init={args.init}",
        f"chain_initial={args.chain_initial}",
        "weight_mode=official_gogps_direct",
        f"effective_start_tow={effective_start_tow:.3f}",
        f"effective_end_tow={effective_end_tow:.3f}",
        f"epochs_loaded={len(measurements)}",
        f"epochs_solved={len(nav_rows)}",
        f"epochs_failed_wls={failed_epochs}",
        f"epochs_without_reference={no_ref_epochs}",
        "",
        "[ERROR_METRICS]",
    ]
    for row in metric_rows[4:]:
        value = row["value"]
        lines.append(f"{row['metric']}={float(value):.6f} {row['unit']}")
    lines.extend(
        [
            "",
            "[OUTPUTS]",
            f"nav_wls={nav_path}",
            f"wls_metrics={metrics_path}",
            f"satellite_residuals={residual_path if residual_rows else 'not_written'}",
        ]
    )
    os.makedirs(out_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return summary_path, lines


def main():
    parser = argparse.ArgumentParser(description="Run sequence-level GPS+BDS pseudorange WLS validation.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--gnss-raw", default=None)
    parser.add_argument("--doppler", default=None)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--systems", nargs="*", default=None, help="GNSS systems, e.g. G C")
    parser.add_argument("--init", choices=("config", "reference_first", "zero"), default="config")
    parser.add_argument("--no-chain-initial", action="store_true", help="Do not initialize each epoch from previous WLS result.")
    parser.add_argument("--min-std", type=float, default=None, help="Deprecated compatibility option; official goGPS weights are used directly.")
    parser.add_argument("--base-std", type=float, default=None, help="Deprecated compatibility option; official goGPS weights are used directly.")
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--tol", type=float, default=1.0e-4)
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--end-tow", type=float, default=None)
    args = parser.parse_args()
    args.chain_initial = not args.no_chain_initial

    summary_path, lines = run_wls_sequence(args)
    print(f"[WLS_SEQUENCE] summary={summary_path}")
    for line in lines:
        if line.startswith("err_") or line.startswith("epochs_"):
            print(line)


if __name__ == "__main__":
    main()
