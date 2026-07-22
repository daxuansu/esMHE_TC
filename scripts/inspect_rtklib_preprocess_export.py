#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Inspect GraphGNSSLib/RTKLIB GNSS preprocessing CSV exports.

This script is intentionally outside the EKF/MHE loop.  It validates the
preprocessed GNSS chain before the measurements are consumed by the estimator.
"""

import argparse
import csv
import math
import os
from collections import Counter, defaultdict

import numpy as np


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _as_float(row, key, default=np.nan):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _safe_stats(values):
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"count": 0, "min": np.nan, "mean": np.nan, "max": np.nan, "std": np.nan}
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
    }


def _format_stats(name, stats, unit=""):
    suffix = f" {unit}" if unit else ""
    if stats["count"] == 0:
        return f"{name}: count=0"
    return (
        f"{name}: count={stats['count']}, "
        f"min={stats['min']:.6f}{suffix}, "
        f"mean={stats['mean']:.6f}{suffix}, "
        f"max={stats['max']:.6f}{suffix}, "
        f"std={stats['std']:.6f}{suffix}"
    )


def inspect_exports(export_dir):
    gnss_path = os.path.join(export_dir, "gnss_raw.csv")
    doppler_path = os.path.join(export_dir, "doppler_velocity.csv")
    gnss_rows = _read_csv(gnss_path)
    doppler_rows = _read_csv(doppler_path)

    sys_counts = Counter(row.get("sys", "UNKNOWN") for row in gnss_rows)
    epoch_counts = defaultdict(lambda: Counter())
    for row in gnss_rows:
        tow = row.get("tow", "")
        epoch_counts[tow][row.get("sys", "UNKNOWN")] += 1

    sat_norm = []
    corr_minus_raw = []
    elevations = []
    snrs = []
    iono = []
    trop = []
    sat_clk = []
    gogps_weight = []
    code_bias_corr = []
    for row in gnss_rows:
        sx = _as_float(row, "sat_x_m")
        sy = _as_float(row, "sat_y_m")
        sz = _as_float(row, "sat_z_m")
        if np.all(np.isfinite([sx, sy, sz])):
            sat_norm.append(math.sqrt(sx * sx + sy * sy + sz * sz))
        corr_minus_raw.append(_as_float(row, "pseudorange_corr_m") - _as_float(row, "pseudorange_raw_m"))
        elevations.append(_as_float(row, "elevation_deg"))
        snrs.append(_as_float(row, "snr_dbhz"))
        iono.append(_as_float(row, "iono_m"))
        trop.append(_as_float(row, "trop_m"))
        sat_clk.append(_as_float(row, "sat_clk_m"))
        gogps_weight.append(_as_float(row, "gogps_weight"))
        code_bias_corr.append(_as_float(row, "code_bias_corr_m"))

    doppler_speed = []
    doppler_cov_x = []
    doppler_cov_y = []
    doppler_cov_z = []
    for row in doppler_rows:
        vx = _as_float(row, "vx_ecef_mps")
        vy = _as_float(row, "vy_ecef_mps")
        vz = _as_float(row, "vz_ecef_mps")
        if np.all(np.isfinite([vx, vy, vz])):
            doppler_speed.append(math.sqrt(vx * vx + vy * vy + vz * vz))
        doppler_cov_x.append(_as_float(row, "cov_x"))
        doppler_cov_y.append(_as_float(row, "cov_y"))
        doppler_cov_z.append(_as_float(row, "cov_z"))

    epoch_total = np.asarray([sum(counts.values()) for counts in epoch_counts.values()], dtype=float)
    epoch_gps = np.asarray(
        [counts.get("GPS", 0) + counts.get("G", 0) for counts in epoch_counts.values()],
        dtype=float,
    )
    epoch_bds = np.asarray(
        [counts.get("BeiDou", 0) + counts.get("BDS", 0) + counts.get("C", 0) for counts in epoch_counts.values()],
        dtype=float,
    )

    lines = []
    lines.append("[RTKLIB_PREPROCESS_EXPORT]")
    lines.append(f"export_dir={export_dir}")
    lines.append(f"gnss_rows={len(gnss_rows)}")
    lines.append(f"doppler_rows={len(doppler_rows)}")
    lines.append(f"gnss_epochs={len(epoch_counts)}")
    lines.append("system_counts=" + ", ".join(f"{k}:{v}" for k, v in sorted(sys_counts.items())))
    lines.append(_format_stats("satellites_per_epoch", _safe_stats(epoch_total), "sat"))
    lines.append(_format_stats("gps_per_epoch", _safe_stats(epoch_gps), "sat"))
    lines.append(_format_stats("beidou_per_epoch", _safe_stats(epoch_bds), "sat"))
    lines.append(_format_stats("elevation", _safe_stats(elevations), "deg"))
    lines.append(_format_stats("snr", _safe_stats(snrs), "dB-Hz"))
    lines.append(_format_stats("sat_pos_norm", _safe_stats(sat_norm), "m"))
    lines.append(_format_stats("pseudorange_corr_minus_raw", _safe_stats(corr_minus_raw), "m"))
    lines.append(_format_stats("sat_clk", _safe_stats(sat_clk), "m"))
    lines.append(_format_stats("code_bias_corr", _safe_stats(code_bias_corr), "m"))
    lines.append(_format_stats("iono", _safe_stats(iono), "m"))
    lines.append(_format_stats("trop", _safe_stats(trop), "m"))
    lines.append(_format_stats("gogps_weight", _safe_stats(gogps_weight)))
    lines.append(_format_stats("doppler_speed", _safe_stats(doppler_speed), "m/s"))
    lines.append(_format_stats("doppler_cov_x", _safe_stats(doppler_cov_x)))
    lines.append(_format_stats("doppler_cov_y", _safe_stats(doppler_cov_y)))
    lines.append(_format_stats("doppler_cov_z", _safe_stats(doppler_cov_z)))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Inspect RTKLIB preprocessing CSV exports.")
    parser.add_argument(
        "--export-dir",
        default=os.path.join(PROJECT_DIR, "dataset", "gnss_preprocessed"),
        help="Directory containing gnss_raw.csv and doppler_velocity.csv",
    )
    parser.add_argument("--out", default=None, help="Optional report output path")
    args = parser.parse_args()

    report = inspect_exports(args.export_dir)
    print(report)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
