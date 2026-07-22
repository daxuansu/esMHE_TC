#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Stage 1 TC-KF validation: single-epoch pseudorange EKF update.

This stage intentionally does not use IMU propagation.  It validates the
pseudorange residual, clock sign, Jacobian, and official goGPS weighting before
connecting the GNSS update to the INS/EKF pipeline.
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
from tc_ekf.pseudorange_epoch import pseudorange_ekf_update  # noqa: E402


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
                rows.append({"tow": tow, "blh": blh, "ecef": Earth.blh2ecef(blh)})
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


def _initial_xyz_from_config(cfg: dict, fallback_xyz: np.ndarray) -> np.ndarray:
    init_blh_deg = cfg.get("initial_state", {}).get("position_blh_deg_m")
    if init_blh_deg is None:
        return fallback_xyz.copy()
    return Earth.blh2ecef(
        np.array(
            [
                math.radians(float(init_blh_deg[0])),
                math.radians(float(init_blh_deg[1])),
                float(init_blh_deg[2]),
            ],
            dtype=float,
        )
    )


def _rms(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(np.sqrt(np.mean(arr * arr))) if arr.size else np.nan


def _mean(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(np.mean(arr)) if arr.size else np.nan


def _max_abs(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(np.max(np.abs(arr))) if arr.size else np.nan


def _write_csv(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _make_prior_state(args, cfg, ref, wls_sol, config_xyz):
    if args.prior_source == "wls":
        x = np.array(
            [
                wls_sol["xyz"][0],
                wls_sol["xyz"][1],
                wls_sol["xyz"][2],
                wls_sol["clock_gps_m"],
                wls_sol["clock_bds_m"],
            ],
            dtype=float,
        )
    elif args.prior_source == "reference":
        x = np.array([ref["ecef"][0], ref["ecef"][1], ref["ecef"][2], 0.0, 0.0], dtype=float)
    else:
        x = np.array([config_xyz[0], config_xyz[1], config_xyz[2], 0.0, 0.0], dtype=float)

    if args.prior_perturb_ecef_m is not None:
        perturb = np.asarray(args.prior_perturb_ecef_m, dtype=float).reshape(3)
        x[:3] += perturb
    return x


def run_stage1(args):
    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    gnss_cfg = cfg.get("gnss", {})

    gnss_raw_path = _resolve_project_path(args.gnss_raw or data_cfg["gnss_raw_path"])
    doppler_path = _resolve_project_path(args.doppler or data_cfg.get("doppler_path", ""))
    truth_path = _resolve_project_path(args.truth or data_cfg["truth_path"])
    out_dir = _resolve_project_path(args.out_dir or os.path.join(data_cfg.get("output_dir", "./outputs"), "tc_kf_stage1"))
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

    config_xyz = _initial_xyz_from_config(cfg, ref_rows[0]["ecef"])
    prior_cov = np.diag(
        [
            args.prior_position_std_m**2,
            args.prior_position_std_m**2,
            args.prior_position_std_m**2,
            args.prior_clock_std_m**2,
            args.prior_clock_std_m**2,
        ]
    )

    ref_start = float(ref_rows[0]["tow"])
    ref_end = float(ref_rows[-1]["tow"])
    start_tow = ref_start if args.start_tow is None else args.start_tow
    end_tow = ref_end if args.end_tow is None else args.end_tow

    nav_rows = []
    failed_wls = 0
    failed_update = 0
    no_ref = 0
    last_wls_xyz = config_xyz.copy()

    for meas in measurements:
        if meas.tow < start_tow or meas.tow > end_tow:
            continue
        ref, ref_dt = _nearest_reference(ref_rows, meas.tow, args.max_ref_dt)
        if ref is None:
            no_ref += 1
            continue

        wls_sol = solve_dual_clock_preprocessed_wls(meas, last_wls_xyz, max_iter=args.wls_max_iter, tol=args.tol)
        if wls_sol is None:
            failed_wls += 1
            continue
        last_wls_xyz = wls_sol["xyz"].copy()

        prior_state = _make_prior_state(args, cfg, ref, wls_sol, config_xyz)
        upd = pseudorange_ekf_update(prior_state, prior_cov, meas)
        if upd is None:
            failed_update += 1
            continue

        state = upd["state"]
        err_kf = Earth.global2local(ref["blh"], Earth.ecef2blh(state[:3]))
        err_wls = Earth.global2local(ref["blh"], Earth.ecef2blh(wls_sol["xyz"]))
        diff_kf_wls = state[:3] - wls_sol["xyz"]

        nav_rows.append(
            {
                "tow": f"{meas.tow:.3f}",
                "ref_dt_s": f"{ref_dt:.6f}",
                "num_obs": int(upd["num_obs"]),
                "kf_x_ecef_m": f"{state[0]:.6f}",
                "kf_y_ecef_m": f"{state[1]:.6f}",
                "kf_z_ecef_m": f"{state[2]:.6f}",
                "kf_clock_gps_m": f"{state[3]:.6f}",
                "kf_clock_bds_m": f"{state[4]:.6f}",
                "wls_x_ecef_m": f"{wls_sol['xyz'][0]:.6f}",
                "wls_y_ecef_m": f"{wls_sol['xyz'][1]:.6f}",
                "wls_z_ecef_m": f"{wls_sol['xyz'][2]:.6f}",
                "wls_clock_gps_m": f"{wls_sol['clock_gps_m']:.6f}",
                "wls_clock_bds_m": f"{wls_sol['clock_bds_m']:.6f}",
                "kf_err_n_m": f"{err_kf[0]:.6f}",
                "kf_err_e_m": f"{err_kf[1]:.6f}",
                "kf_err_d_m": f"{err_kf[2]:.6f}",
                "kf_err_h_m": f"{np.linalg.norm(err_kf[:2]):.6f}",
                "kf_err_3d_m": f"{np.linalg.norm(err_kf):.6f}",
                "wls_err_h_m": f"{np.linalg.norm(err_wls[:2]):.6f}",
                "wls_err_3d_m": f"{np.linalg.norm(err_wls):.6f}",
                "kf_wls_diff_3d_m": f"{np.linalg.norm(diff_kf_wls):.9f}",
                "dx_norm_m": f"{np.linalg.norm(upd['dx'][:3]):.9f}",
                "dx_clock_gps_m": f"{upd['dx'][3]:.9f}",
                "dx_clock_bds_m": f"{upd['dx'][4]:.9f}",
                "prefit_rms_m": f"{upd['prefit_rms_m']:.6f}",
                "postfit_rms_m": f"{upd['postfit_rms_m']:.6f}",
                "prefit_max_abs_m": f"{upd['prefit_max_abs_m']:.6f}",
                "postfit_max_abs_m": f"{upd['postfit_max_abs_m']:.6f}",
                "normal_cond": f"{upd['normal_cond']:.6e}",
            }
        )

    if not nav_rows:
        raise RuntimeError("Stage 1 TC-KF produced no valid epochs")

    fields = list(nav_rows[0].keys())
    nav_path = os.path.join(out_dir, "nav_tc_kf_stage1.csv")
    metrics_path = os.path.join(out_dir, "tc_kf_stage1_metrics.csv")
    summary_path = os.path.join(out_dir, "tc_kf_stage1_summary.txt")
    _write_csv(nav_path, nav_rows, fields)

    metrics = {
        key: np.asarray([float(row[key]) for row in nav_rows], dtype=float)
        for key in fields
        if key not in ("tow",)
    }
    metric_rows = [
        {"metric": "epochs_loaded", "value": len(measurements), "unit": "epoch"},
        {"metric": "epochs_updated", "value": len(nav_rows), "unit": "epoch"},
        {"metric": "epochs_no_reference", "value": no_ref, "unit": "epoch"},
        {"metric": "epochs_failed_wls", "value": failed_wls, "unit": "epoch"},
        {"metric": "epochs_failed_update", "value": failed_update, "unit": "epoch"},
        {"metric": "kf_err_h_rmse", "value": _rms(metrics["kf_err_h_m"]), "unit": "m"},
        {"metric": "kf_err_3d_rmse", "value": _rms(metrics["kf_err_3d_m"]), "unit": "m"},
        {"metric": "wls_err_h_rmse", "value": _rms(metrics["wls_err_h_m"]), "unit": "m"},
        {"metric": "wls_err_3d_rmse", "value": _rms(metrics["wls_err_3d_m"]), "unit": "m"},
        {"metric": "kf_wls_diff_3d_rms", "value": _rms(metrics["kf_wls_diff_3d_m"]), "unit": "m"},
        {"metric": "kf_wls_diff_3d_max", "value": _max_abs(metrics["kf_wls_diff_3d_m"]), "unit": "m"},
        {"metric": "prefit_rms_mean", "value": _mean(metrics["prefit_rms_m"]), "unit": "m"},
        {"metric": "postfit_rms_mean", "value": _mean(metrics["postfit_rms_m"]), "unit": "m"},
    ]
    _write_csv(metrics_path, metric_rows, ["metric", "value", "unit"])

    lines = [
        "[TC_KF_STAGE1]",
        f"gnss_raw_path={gnss_raw_path}",
        f"truth_path={truth_path}",
        f"prior_source={args.prior_source}",
        f"state=[x_ecef,y_ecef,z_ecef,b_G,b_C]",
        "residual=meas-(rho+sagnac+b_sys)",
        "R_i=pseudorangeSigma(obs)^2; shared with TC-MHE",
        f"prior_position_std_m={args.prior_position_std_m}",
        f"prior_clock_std_m={args.prior_clock_std_m}",
        f"epochs_loaded={len(measurements)}",
        f"epochs_updated={len(nav_rows)}",
        f"epochs_no_reference={no_ref}",
        f"epochs_failed_wls={failed_wls}",
        f"epochs_failed_update={failed_update}",
        "",
        "[METRICS]",
    ]
    for row in metric_rows[5:]:
        lines.append(f"{row['metric']}={float(row['value']):.9f} {row['unit']}")
    lines.extend(["", "[OUTPUTS]", f"nav={nav_path}", f"metrics={metrics_path}"])

    os.makedirs(out_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return summary_path, lines


def main():
    parser = argparse.ArgumentParser(description="Run Stage 1 TC-KF single-epoch pseudorange update validation.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--gnss-raw", default=None)
    parser.add_argument("--doppler", default=None)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--prior-source", choices=("wls", "config", "reference"), default="wls")
    parser.add_argument("--prior-position-std-m", type=float, default=1.0e6)
    parser.add_argument("--prior-clock-std-m", type=float, default=1.0e6)
    parser.add_argument("--prior-perturb-ecef-m", type=float, nargs=3, default=None)
    parser.add_argument("--wls-max-iter", type=int, default=10)
    parser.add_argument("--tol", type=float, default=1.0e-4)
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--end-tow", type=float, default=None)
    args = parser.parse_args()

    summary_path, lines = run_stage1(args)
    print(f"[TC_KF_STAGE1] summary={summary_path}")
    for line in lines:
        if line.startswith("epochs_") or line.startswith("kf_") or line.startswith("wls_") or line.startswith("prefit") or line.startswith("postfit"):
            print(line)


if __name__ == "__main__":
    main()
