#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Diagnose pseudorange model consistency against reference positions.

The script does not run EKF/MHE.  It checks whether the preprocessed
pseudorange model is internally consistent at the reference trajectory by
estimating only receiver clock terms and inspecting remaining residuals.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import yaml


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common.earth import Earth  # noqa: E402
from gnss.measurement import build_preprocessed_tc_measurements  # noqa: E402
from gnss.residual import sagnac_correction_m  # noqa: E402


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


def _is_gps(sys_name: str) -> bool:
    return sys_name in ("G", "GPS")


def _sys_key(sys_name: str) -> str:
    return "G" if _is_gps(sys_name) else "C"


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


def _std(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.std(arr))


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


def _estimate_constellation_clocks(obs_rows, weight_mode: str):
    clocks = {}
    for sys_key in ("G", "C"):
        vals = []
        weights = []
        for row in obs_rows:
            if row["sys_key"] != sys_key:
                continue
            vals.append(row["raw_residual_no_clock_m"])
            if weight_mode == "gogps":
                weights.append(max(row["gogps_weight"], 1.0e-12))
            else:
                weights.append(1.0)
        if vals:
            vals = np.asarray(vals, dtype=float)
            weights = np.asarray(weights, dtype=float)
            clocks[sys_key] = float(np.sum(weights * vals) / np.sum(weights))
        else:
            clocks[sys_key] = np.nan
    return clocks


def _build_epoch_rows(meas, ref_ecef, sagnac_mode: str):
    rows = []
    for obs in meas.observations:
        sat_xyz = np.asarray(obs.sat_xyz, dtype=float).reshape(3)
        if not np.all(np.isfinite(sat_xyz)):
            continue
        rho = float(np.linalg.norm(ref_ecef - sat_xyz))
        if rho <= 1.0:
            continue
        sag = sagnac_correction_m(sat_xyz, ref_ecef)
        if sagnac_mode == "negative":
            sag_used = -sag
        elif sagnac_mode == "none":
            sag_used = 0.0
        else:
            sag_used = sag
        rows.append(
            {
                "sys_key": _sys_key(obs.sys),
                "sys": obs.sys,
                "sat": obs.sat,
                "prn": int(obs.prn),
                "rho_m": rho,
                "sagnac_m": sag,
                "sagnac_used_m": sag_used,
                "pseudorange_corr_m": float(obs.pseudorange),
                "raw_residual_no_clock_m": float(obs.pseudorange - (rho + sag_used)),
                "elevation_deg": float(obs.elevation_deg),
                "snr_dbhz": float(obs.snr),
                "gogps_weight": float(obs.gogps_weight),
                "iono_m": float(obs.iono_m),
                "trop_m": float(obs.trop_m),
                "sat_clk_drift_mps": float(obs.sat_clk_drift_mps),
                "code_bias_corr_m": float(obs.code_bias_corr_m),
            }
        )
    return rows


def _summarize_group(rows, name):
    residuals = [row["clock_removed_residual_m"] for row in rows]
    return {
        "group": name,
        "count": len(rows),
        "mean_m": _mean(residuals),
        "std_m": _std(residuals),
        "rms_m": _rms(residuals),
        "max_abs_m": _max_abs(residuals),
        "mean_elevation_deg": _mean([row["elevation_deg"] for row in rows]),
        "mean_snr_dbhz": _mean([row["snr_dbhz"] for row in rows]),
        "mean_weight": _mean([row["gogps_weight"] for row in rows]),
    }


def diagnose(args):
    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    gnss_cfg = cfg.get("gnss", {})
    gnss_raw_path = _resolve_project_path(args.gnss_raw or data_cfg["gnss_raw_path"])
    doppler_path = _resolve_project_path(args.doppler or data_cfg.get("doppler_path", ""))
    truth_path = _resolve_project_path(args.truth or data_cfg["truth_path"])
    out_dir = _resolve_project_path(args.out_dir)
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

    ref_start = ref_rows[0]["tow"]
    ref_end = ref_rows[-1]["tow"]
    start_tow = ref_start if args.start_tow is None else args.start_tow
    end_tow = ref_end if args.end_tow is None else args.end_tow

    epoch_rows = []
    sat_rows = []
    variant_rows = []
    skipped_no_ref = 0

    for meas in measurements:
        if meas.tow < start_tow or meas.tow > end_tow:
            continue
        ref, ref_dt = _nearest_reference(ref_rows, meas.tow, args.max_ref_dt)
        if ref is None:
            skipped_no_ref += 1
            continue

        variant_stats = {}
        selected_obs_rows = None
        selected_clocks = None
        for sagnac_mode in ("positive", "negative", "none"):
            obs_rows = _build_epoch_rows(meas, ref["ecef"], sagnac_mode=sagnac_mode)
            clocks = _estimate_constellation_clocks(obs_rows, weight_mode=args.clock_weight)
            residuals = []
            for row in obs_rows:
                clk = clocks[row["sys_key"]]
                if np.isfinite(clk):
                    residuals.append(row["raw_residual_no_clock_m"] - clk)
            variant_stats[sagnac_mode] = _rms(residuals)
            variant_rows.append(
                {
                    "tow": f"{meas.tow:.3f}",
                    "sagnac_mode": sagnac_mode,
                    "residual_rms_m": f"{_rms(residuals):.6f}",
                    "clock_gps_m": f"{clocks['G']:.6f}",
                    "clock_bds_m": f"{clocks['C']:.6f}",
                    "num_obs": len(obs_rows),
                }
            )
            if sagnac_mode == args.sagnac_mode:
                selected_obs_rows = obs_rows
                selected_clocks = clocks

        if selected_obs_rows is None:
            continue

        for row in selected_obs_rows:
            clk = selected_clocks[row["sys_key"]]
            row["tow"] = meas.tow
            row["ref_dt_s"] = ref_dt
            row["clock_m"] = clk
            row["clock_removed_residual_m"] = row["raw_residual_no_clock_m"] - clk if np.isfinite(clk) else np.nan
            sat_rows.append(row)

        gps_rows = [row for row in selected_obs_rows if row["sys_key"] == "G"]
        bds_rows = [row for row in selected_obs_rows if row["sys_key"] == "C"]
        all_res = [row["clock_removed_residual_m"] for row in selected_obs_rows if "clock_removed_residual_m" in row]
        gps_res = [row["clock_removed_residual_m"] for row in gps_rows if "clock_removed_residual_m" in row]
        bds_res = [row["clock_removed_residual_m"] for row in bds_rows if "clock_removed_residual_m" in row]
        epoch_rows.append(
            {
                "tow": f"{meas.tow:.3f}",
                "ref_dt_s": f"{ref_dt:.6f}",
                "num_obs": len(selected_obs_rows),
                "num_gps": len(gps_rows),
                "num_bds": len(bds_rows),
                "clock_gps_m": f"{selected_clocks['G']:.6f}",
                "clock_bds_m": f"{selected_clocks['C']:.6f}",
                "clock_diff_bds_minus_gps_m": f"{selected_clocks['C'] - selected_clocks['G']:.6f}",
                "residual_rms_all_m": f"{_rms(all_res):.6f}",
                "residual_rms_gps_m": f"{_rms(gps_res):.6f}",
                "residual_rms_bds_m": f"{_rms(bds_res):.6f}",
                "residual_max_abs_all_m": f"{_max_abs(all_res):.6f}",
                "sagnac_rms_positive_m": f"{variant_stats['positive']:.6f}",
                "sagnac_rms_negative_m": f"{variant_stats['negative']:.6f}",
                "sagnac_rms_none_m": f"{variant_stats['none']:.6f}",
                "mean_elevation_deg": f"{_mean([r['elevation_deg'] for r in selected_obs_rows]):.6f}",
                "min_elevation_deg": f"{min(r['elevation_deg'] for r in selected_obs_rows):.6f}",
                "mean_snr_dbhz": f"{_mean([r['snr_dbhz'] for r in selected_obs_rows]):.6f}",
            }
        )

    if not sat_rows:
        raise RuntimeError("No diagnostic satellite residuals were produced")

    grouped = defaultdict(list)
    for row in sat_rows:
        grouped[f"sys_{row['sys_key']}"].append(row)
        grouped[f"sat_{row['sat']}"].append(row)
        el = row["elevation_deg"]
        if el < 15:
            key = "elevation_<15"
        elif el < 30:
            key = "elevation_15_30"
        elif el < 45:
            key = "elevation_30_45"
        elif el < 60:
            key = "elevation_45_60"
        else:
            key = "elevation_>=60"
        grouped[key].append(row)
        snr = row["snr_dbhz"]
        if snr < 25:
            key = "snr_<25"
        elif snr < 35:
            key = "snr_25_35"
        elif snr < 45:
            key = "snr_35_45"
        else:
            key = "snr_>=45"
        grouped[key].append(row)

    group_rows = [_summarize_group(rows, name) for name, rows in sorted(grouped.items())]
    group_rows.sort(key=lambda row: (0 if row["group"].startswith("sys_") else 1, row["group"]))

    worst_sat_rows = sorted(sat_rows, key=lambda row: abs(row["clock_removed_residual_m"]), reverse=True)[: args.top_n]
    worst_epoch_rows = sorted(
        epoch_rows,
        key=lambda row: float(row["residual_rms_all_m"]) if row["residual_rms_all_m"] != "nan" else -1.0,
        reverse=True,
    )[: args.top_n]

    os.makedirs(out_dir, exist_ok=True)
    epoch_path = os.path.join(out_dir, "epoch_model_diagnostics.csv")
    sat_path = os.path.join(out_dir, "satellite_model_residuals.csv")
    group_path = os.path.join(out_dir, "group_residual_summary.csv")
    variant_path = os.path.join(out_dir, "sagnac_variant_summary.csv")
    summary_path = os.path.join(out_dir, "pseudorange_model_summary.txt")

    _write_csv(
        epoch_path,
        epoch_rows,
        [
            "tow",
            "ref_dt_s",
            "num_obs",
            "num_gps",
            "num_bds",
            "clock_gps_m",
            "clock_bds_m",
            "clock_diff_bds_minus_gps_m",
            "residual_rms_all_m",
            "residual_rms_gps_m",
            "residual_rms_bds_m",
            "residual_max_abs_all_m",
            "sagnac_rms_positive_m",
            "sagnac_rms_negative_m",
            "sagnac_rms_none_m",
            "mean_elevation_deg",
            "min_elevation_deg",
            "mean_snr_dbhz",
        ],
    )
    _write_csv(
        sat_path,
        sat_rows,
        [
            "tow",
            "ref_dt_s",
            "sys",
            "sys_key",
            "sat",
            "prn",
            "pseudorange_corr_m",
            "rho_m",
            "sagnac_m",
            "sagnac_used_m",
            "raw_residual_no_clock_m",
            "clock_m",
            "clock_removed_residual_m",
            "elevation_deg",
            "snr_dbhz",
            "gogps_weight",
            "iono_m",
            "trop_m",
            "sat_clk_drift_mps",
            "code_bias_corr_m",
        ],
    )
    _write_csv(
        group_path,
        group_rows,
        [
            "group",
            "count",
            "mean_m",
            "std_m",
            "rms_m",
            "max_abs_m",
            "mean_elevation_deg",
            "mean_snr_dbhz",
            "mean_weight",
        ],
    )
    _write_csv(variant_path, variant_rows, ["tow", "sagnac_mode", "residual_rms_m", "clock_gps_m", "clock_bds_m", "num_obs"])

    all_res = [row["clock_removed_residual_m"] for row in sat_rows]
    gps_res = [row["clock_removed_residual_m"] for row in sat_rows if row["sys_key"] == "G"]
    bds_res = [row["clock_removed_residual_m"] for row in sat_rows if row["sys_key"] == "C"]
    sag_pos = [float(row["sagnac_rms_positive_m"]) for row in epoch_rows]
    sag_neg = [float(row["sagnac_rms_negative_m"]) for row in epoch_rows]
    sag_none = [float(row["sagnac_rms_none_m"]) for row in epoch_rows]

    lines = [
        "[PSEUDORANGE_MODEL_DIAGNOSTIC]",
        f"gnss_raw_path={gnss_raw_path}",
        f"truth_path={truth_path}",
        f"systems={','.join(systems)}",
        f"sagnac_mode={args.sagnac_mode}",
        f"clock_weight={args.clock_weight}",
        f"start_tow={start_tow:.3f}",
        f"end_tow={end_tow:.3f}",
        f"epochs_diagnosed={len(epoch_rows)}",
        f"satellite_residual_rows={len(sat_rows)}",
        f"skipped_no_reference={skipped_no_ref}",
        "",
        "[REFERENCE_POSITION_CLOCK_REMOVED_RESIDUALS]",
        f"all_rms_m={_rms(all_res):.6f}",
        f"all_mean_m={_mean(all_res):.6f}",
        f"all_std_m={_std(all_res):.6f}",
        f"all_max_abs_m={_max_abs(all_res):.6f}",
        f"gps_rms_m={_rms(gps_res):.6f}",
        f"bds_rms_m={_rms(bds_res):.6f}",
        "",
        "[SAGNAC_VARIANT_EPOCH_RMS_MEAN]",
        f"positive_m={_mean(sag_pos):.6f}",
        f"negative_m={_mean(sag_neg):.6f}",
        f"none_m={_mean(sag_none):.6f}",
        "",
        "[WORST_EPOCHS_BY_REFERENCE_RESIDUAL_RMS]",
    ]
    for row in worst_epoch_rows:
        lines.append(
            f"tow={row['tow']} rms={row['residual_rms_all_m']}m "
            f"gps={row['num_gps']} bds={row['num_bds']} "
            f"max_abs={row['residual_max_abs_all_m']}m"
        )
    lines.append("")
    lines.append("[WORST_SATELLITE_RESIDUALS]")
    for row in worst_sat_rows:
        lines.append(
            f"tow={row['tow']:.3f} {row['sat']} residual={row['clock_removed_residual_m']:.3f}m "
            f"el={row['elevation_deg']:.1f}deg snr={row['snr_dbhz']:.1f} weight={row['gogps_weight']:.3e}"
        )
    lines.extend(
        [
            "",
            "[OUTPUTS]",
            f"epoch_model_diagnostics={epoch_path}",
            f"satellite_model_residuals={sat_path}",
            f"group_residual_summary={group_path}",
            f"sagnac_variant_summary={variant_path}",
        ]
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return summary_path, lines


def main():
    parser = argparse.ArgumentParser(description="Diagnose preprocessed pseudorange model at reference positions.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--gnss-raw", default=None)
    parser.add_argument("--doppler", default=None)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_DIR, "outputs", "pseudorange_model_diagnostic"))
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--sagnac-mode", choices=("positive", "negative", "none"), default="positive")
    parser.add_argument("--clock-weight", choices=("gogps", "uniform"), default="gogps")
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--end-tow", type=float, default=None)
    parser.add_argument("--top-n", type=int, default=12)
    args = parser.parse_args()

    summary_path, lines = diagnose(args)
    print(f"[PSEUDORANGE_MODEL_DIAGNOSTIC] summary={summary_path}")
    for line in lines:
        if line.startswith("all_") or line.startswith("gps_") or line.startswith("bds_") or line.startswith("positive_") or line.startswith("negative_") or line.startswith("none_") or line.startswith("epochs_"):
            print(line)


if __name__ == "__main__":
    main()
