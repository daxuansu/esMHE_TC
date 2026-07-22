#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Sweep simple GNSS observation quality-control rules at WLS level."""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from bisect import bisect_left
from dataclasses import replace

import numpy as np
import yaml


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common.earth import Earth  # noqa: E402
from gnss.measurement import build_preprocessed_tc_measurements  # noqa: E402
from gnss.residual import predict_corrected_pseudorange_m  # noqa: E402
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


def _is_gps(obs) -> bool:
    return obs.sys in ("G", "GPS")


def _is_bds(obs) -> bool:
    return obs.sys in ("C", "BDS", "BeiDou")


def _filter_observations(meas, cfg: dict):
    obs_out = []
    exclude = set(cfg.get("exclude_sats", ()))
    systems = set(cfg.get("systems", ("G", "C")))
    min_snr = cfg.get("min_snr", None)
    min_elev = cfg.get("min_elev", None)
    max_abs_code_bias = cfg.get("max_abs_code_bias", None)
    for obs in meas.observations:
        sys_key = "G" if _is_gps(obs) else "C"
        if sys_key not in systems:
            continue
        if obs.sat in exclude:
            continue
        if min_snr is not None and float(obs.snr) < float(min_snr):
            continue
        if min_elev is not None and float(obs.elevation_deg) < float(min_elev):
            continue
        if max_abs_code_bias is not None and np.isfinite(obs.code_bias_corr_m) and abs(float(obs.code_bias_corr_m)) > float(max_abs_code_bias):
            continue
        obs_out.append(obs)
    return obs_out


def _postfit_filter(meas, sol, threshold_m: float):
    kept = []
    for obs in meas.observations:
        pred = predict_corrected_pseudorange_m(
            sol["xyz"],
            obs,
            clock_gps_m=sol["clock_gps_m"],
            clock_bds_m=sol["clock_bds_m"],
        )
        if not np.isfinite(pred):
            continue
        residual = float(obs.pseudorange) - pred
        if abs(residual) <= threshold_m:
            kept.append(obs)
    return kept


def _solve_with_qc(meas, init_xyz, cfg: dict, min_std: float, base_std: float, max_iter: int, tol: float):
    obs = _filter_observations(meas, cfg)
    if len(obs) < 5:
        return None, 0, 0
    work = replace(meas, observations=obs)
    sol = solve_dual_clock_preprocessed_wls(work, init_xyz, min_std=min_std, base_std=base_std, max_iter=max_iter, tol=tol)
    if sol is None:
        return None, len(obs), 0

    postfit_threshold = cfg.get("postfit_threshold", None)
    if postfit_threshold is None:
        return sol, len(obs), len(obs)

    for _ in range(int(cfg.get("postfit_rounds", 1))):
        obs2 = _postfit_filter(work, sol, float(postfit_threshold))
        if len(obs2) < 5 or len(obs2) == len(work.observations):
            break
        work = replace(meas, observations=obs2)
        sol2 = solve_dual_clock_preprocessed_wls(work, sol["xyz"], min_std=min_std, base_std=base_std, max_iter=max_iter, tol=tol)
        if sol2 is None:
            break
        sol = sol2
    return sol, len(obs), len(work.observations)


def _make_sweep_configs() -> list[dict]:
    configs = [{"name": "baseline"}]
    for snr in (20, 25, 30, 35):
        configs.append({"name": f"snr_ge_{snr}", "min_snr": snr})
    for elev in (20, 25, 30, 35, 40):
        configs.append({"name": f"elev_ge_{elev}", "min_elev": elev})
    for snr, elev in ((25, 25), (25, 30), (30, 25), (30, 30), (30, 35), (35, 30)):
        configs.append({"name": f"snr_ge_{snr}_elev_ge_{elev}", "min_snr": snr, "min_elev": elev})
    worst_progressive = [
        ["G12"],
        ["G12", "C13"],
        ["G12", "C13", "C09"],
        ["G12", "C13", "C09", "G02"],
        ["G12", "C13", "C09", "G02", "C14", "G09", "C16"],
    ]
    for sats in worst_progressive:
        configs.append({"name": "exclude_" + "_".join(sats), "exclude_sats": sats})
    for threshold in (50, 40, 30, 25, 20, 15):
        configs.append({"name": f"postfit_le_{threshold}", "postfit_threshold": threshold, "postfit_rounds": 2})
    for threshold in (40, 30, 25, 20):
        configs.append(
            {
                "name": f"snr_ge_25_postfit_le_{threshold}",
                "min_snr": 25,
                "postfit_threshold": threshold,
                "postfit_rounds": 2,
            }
        )
    for sats in (["G12", "C13", "C09"], ["G12", "C13", "C09", "G02"]):
        for threshold in (50, 40, 30, 25):
            configs.append(
                {
                    "name": "exclude_" + "_".join(sats) + f"_postfit_le_{threshold}",
                    "exclude_sats": sats,
                    "postfit_threshold": threshold,
                    "postfit_rounds": 2,
                }
            )
        configs.append(
            {
                "name": "exclude_" + "_".join(sats) + "_snr_ge_25",
                "exclude_sats": sats,
                "min_snr": 25,
            }
        )
    configs.extend(
        [
            {"name": "gps_only", "systems": ("G",)},
            {"name": "bds_only", "systems": ("C",)},
            {"name": "gps_only_snr_ge_25", "systems": ("G",), "min_snr": 25},
            {"name": "bds_only_snr_ge_25", "systems": ("C",), "min_snr": 25},
        ]
    )
    return configs


def _evaluate_config(measurements, ref_rows, args, cfg):
    ref_start = ref_rows[0]["tow"]
    ref_end = ref_rows[-1]["tow"]
    start_tow = ref_start if args.start_tow is None else args.start_tow
    end_tow = ref_end if args.end_tow is None else args.end_tow

    init_blh = args.initial_blh
    if init_blh is None:
        initial_xyz = ref_rows[0]["ecef"].copy()
    else:
        initial_xyz = Earth.blh2ecef(
            np.array([math.radians(init_blh[0]), math.radians(init_blh[1]), init_blh[2]], dtype=float)
        )

    last_xyz = initial_xyz.copy()
    err_n = []
    err_e = []
    err_d = []
    err_h = []
    err_3d = []
    postfit = []
    num_obs_initial = []
    num_obs_final = []
    solved = 0
    failed = 0
    no_ref = 0

    for meas in measurements:
        if meas.tow < start_tow or meas.tow > end_tow:
            continue
        ref, _dt = _nearest_reference(ref_rows, meas.tow, args.max_ref_dt)
        if ref is None:
            no_ref += 1
            continue
        sol, n_init, n_final = _solve_with_qc(
            meas,
            last_xyz,
            cfg,
            min_std=args.min_std,
            base_std=args.base_std,
            max_iter=args.max_iter,
            tol=args.tol,
        )
        if sol is None:
            failed += 1
            continue
        solved += 1
        last_xyz = sol["xyz"].copy()
        local = Earth.global2local(ref["blh"], Earth.ecef2blh(sol["xyz"]))
        err_n.append(float(local[0]))
        err_e.append(float(local[1]))
        err_d.append(float(local[2]))
        err_h.append(float(np.linalg.norm(local[:2])))
        err_3d.append(float(np.linalg.norm(local)))
        postfit.append(float(sol["postfit_rms_m"]))
        num_obs_initial.append(n_init)
        num_obs_final.append(n_final)

    return {
        "name": cfg["name"],
        "epochs_solved": solved,
        "epochs_failed": failed,
        "epochs_without_ref": no_ref,
        "err_n_rmse_m": _rms(err_n),
        "err_e_rmse_m": _rms(err_e),
        "err_d_rmse_m": _rms(err_d),
        "err_h_rmse_m": _rms(err_h),
        "err_3d_rmse_m": _rms(err_3d),
        "err_h_mean_m": _mean(err_h),
        "err_3d_mean_m": _mean(err_3d),
        "err_h_max_m": _max_abs(err_h),
        "err_3d_max_m": _max_abs(err_3d),
        "postfit_rms_mean_m": _mean(postfit),
        "num_obs_initial_mean": _mean(num_obs_initial),
        "num_obs_final_mean": _mean(num_obs_final),
        "config": str({k: v for k, v in cfg.items() if k != "name"}),
    }


def main():
    parser = argparse.ArgumentParser(description="Sweep WLS-level GNSS QC rules.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_DIR, "outputs", "wls_qc_sweep"))
    parser.add_argument("--min-std", type=float, default=5.0)
    parser.add_argument("--base-std", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=10)
    parser.add_argument("--tol", type=float, default=1.0e-4)
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--end-tow", type=float, default=None)
    args = parser.parse_args()

    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    init_blh = cfg.get("initial_state", {}).get("position_blh_deg_m")
    args.initial_blh = [float(v) for v in init_blh] if init_blh is not None else None
    gnss_raw_path = _resolve_project_path(data_cfg["gnss_raw_path"])
    doppler_path = _resolve_project_path(data_cfg.get("doppler_path", ""))
    truth_path = _resolve_project_path(data_cfg["truth_path"])

    measurements = build_preprocessed_tc_measurements(
        gnss_raw_path,
        doppler_path=doppler_path if os.path.exists(doppler_path) else None,
        systems=("G", "C"),
    )
    ref_rows = _load_reference(truth_path)
    sweep_configs = _make_sweep_configs()
    rows = [_evaluate_config(measurements, ref_rows, args, one) for one in sweep_configs]
    rows.sort(key=lambda row: (np.inf if not np.isfinite(row["err_3d_rmse_m"]) else row["err_3d_rmse_m"]))

    out_dir = _resolve_project_path(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    summary_csv = os.path.join(out_dir, "wls_qc_sweep_summary.csv")
    fields = [
        "name",
        "epochs_solved",
        "epochs_failed",
        "epochs_without_ref",
        "err_n_rmse_m",
        "err_e_rmse_m",
        "err_d_rmse_m",
        "err_h_rmse_m",
        "err_3d_rmse_m",
        "err_h_mean_m",
        "err_3d_mean_m",
        "err_h_max_m",
        "err_3d_max_m",
        "postfit_rms_mean_m",
        "num_obs_initial_mean",
        "num_obs_final_mean",
        "config",
    ]
    _write_csv(summary_csv, rows, fields)

    summary_txt = os.path.join(out_dir, "wls_qc_sweep_summary.txt")
    lines = [
        "[WLS_QC_SWEEP]",
        f"gnss_raw_path={gnss_raw_path}",
        f"truth_path={truth_path}",
        f"configs={len(rows)}",
        "",
        "[TOP_BY_3D_RMSE]",
    ]
    for row in rows[:12]:
        lines.append(
            f"{row['name']}: 3d={row['err_3d_rmse_m']:.3f}m h={row['err_h_rmse_m']:.3f}m "
            f"d={row['err_d_rmse_m']:.3f}m solved={row['epochs_solved']} "
            f"obs={row['num_obs_final_mean']:.2f} postfit={row['postfit_rms_mean_m']:.3f}m"
        )
    lines.extend(["", "[OUTPUTS]", f"summary_csv={summary_csv}"])
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[WLS_QC_SWEEP] summary={summary_txt}")
    for line in lines:
        if ": 3d=" in line:
            print(line)


if __name__ == "__main__":
    main()
