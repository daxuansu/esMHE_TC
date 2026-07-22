#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Convert C++ TC-GINS frontend CSV into the Python TC input layout.

This is a diagnostic bridge: it lets the Python EKF/MHE backend consume the
same per-epoch pseudorange and Doppler frontend exported by the C++ pipeline.
The output layout matches ``gnss.measurement.build_preprocessed_tc_measurements``.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


GNSS_FIELDS = [
    "week",
    "tow",
    "sys",
    "prn",
    "sat_no",
    "total_sv",
    "pseudorange_corr_m",
    "pseudorange_raw_m",
    "carrier_phase_cycle",
    "lambda_m",
    "doppler_hz",
    "snr_dbhz",
    "elevation_deg",
    "azimuth_deg",
    "iono_m",
    "trop_m",
    "iono_var",
    "trop_var",
    "sat_clk_m",
    "sat_clk_drift_mps",
    "sat_x_m",
    "sat_y_m",
    "sat_z_m",
    "sat_vx_mps",
    "sat_vy_mps",
    "sat_vz_mps",
    "receiver_x_m",
    "receiver_y_m",
    "receiver_z_m",
    "code_bias_corr_m",
    "gogps_weight",
    "gogps_q",
    "visible",
]

DOPPLER_FIELDS = [
    "week",
    "tow",
    "vx_ecef_mps",
    "vy_ecef_mps",
    "vz_ecef_mps",
    "clock_drift_mps",
    "cov_x",
    "cov_y",
    "cov_z",
    "doppler_res_norm",
    "used_sats",
    "doppler_velocity_std_mps",
]


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        text = row.get(key, "")
        if text is None or str(text).strip() == "":
            return float(default)
        return float(text)
    except (TypeError, ValueError):
        return float(default)


def _text(row: dict[str, str], key: str, default: str = "") -> str:
    value = row.get(key, default)
    return default if value is None else str(value)


def _fmt(value: float, digits: int = 9) -> str:
    return f"{float(value):.{digits}f}"


def _paper_weight_like_cpp(row: dict[str, str]) -> tuple[float, float]:
    # Diagnostic only: the estimator recomputes the final paper covariance.
    # Keeping these fields close to the previous Python layout makes old
    # inspection tools continue to work.
    import math

    elevation = max(_float(row, "elevation_deg", 15.0), 15.0)
    snr = _float(row, "cn0_dbhz", 45.0)
    sin_el = math.sin(math.radians(elevation))
    denominator = 10.0 ** (-(snr - 45.0) / 32.0)
    low_snr_reference = 10.0 ** (-(10.0 - 45.0) / 32.0)
    linear_term = ((30.0 / low_snr_reference) - 1.0) * ((snr - 45.0) / (10.0 - 45.0)) + 1.0
    weight = sin_el * sin_el / max(denominator * linear_term, 1.0e-12)
    q = 1.0 / max(weight, 1.0e-12)
    return float(weight), float(q)


def convert(cpp_csv: Path, out_dir: Path, doppler_default_std_mps: float, ekf_doppler_cov_scale: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    gnss_out = out_dir / "gnss_raw.csv"
    doppler_out = out_dir / "doppler_velocity.csv"
    summary_out = out_dir / "cpp_frontend_conversion_summary.txt"

    with cpp_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f"No rows loaded from {cpp_csv}")

    # C++/RTKLIB frontend rejects observations below the physical horizon before
    # they enter the estimator. Do not clamp them to zero; that would turn an
    # invalid line-of-sight into a valid low-elevation factor.
    usable_rows = [row for row in rows if _float(row, "elevation_deg", -90.0) >= 0.0]
    negative_elevation_dropped = len(rows) - len(usable_rows)
    if not usable_rows:
        raise RuntimeError(f"No usable rows remain after dropping negative elevations from {cpp_csv}")

    epoch_counts: dict[tuple[str, str], int] = defaultdict(int)
    for row in usable_rows:
        epoch_counts[(_text(row, "week"), _text(row, "tow"))] += 1

    with gnss_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=GNSS_FIELDS)
        writer.writeheader()
        for row in usable_rows:
            weight, q = _paper_weight_like_cpp(row)
            writer.writerow(
                {
                    "week": _text(row, "week"),
                    "tow": _text(row, "tow"),
                    "sys": _text(row, "sys"),
                    "prn": _text(row, "prn"),
                    "sat_no": _text(row, "prn"),
                    "total_sv": epoch_counts[(_text(row, "week"), _text(row, "tow"))],
                    "pseudorange_corr_m": _text(row, "pseudorange_corrected_m"),
                    "pseudorange_raw_m": _text(row, "pseudorange_m"),
                    "carrier_phase_cycle": "",
                    "lambda_m": _text(row, "wavelength_m"),
                    "doppler_hz": _text(row, "doppler_hz"),
                    "snr_dbhz": _text(row, "cn0_dbhz"),
                    "elevation_deg": _fmt(_float(row, "elevation_deg", 0.0), 6),
                    "azimuth_deg": _text(row, "azimuth_deg"),
                    "iono_m": _text(row, "iono_m"),
                    "trop_m": _text(row, "trop_m"),
                    "iono_var": "",
                    "trop_var": "",
                    "sat_clk_m": _text(row, "sat_clk_m"),
                    "sat_clk_drift_mps": "",
                    "sat_x_m": _text(row, "sat_x_m"),
                    "sat_y_m": _text(row, "sat_y_m"),
                    "sat_z_m": _text(row, "sat_z_m"),
                    "sat_vx_mps": _text(row, "sat_vx_mps"),
                    "sat_vy_mps": _text(row, "sat_vy_mps"),
                    "sat_vz_mps": _text(row, "sat_vz_mps"),
                    "receiver_x_m": _text(row, "rtklib_wls_x_m"),
                    "receiver_y_m": _text(row, "rtklib_wls_y_m"),
                    "receiver_z_m": _text(row, "rtklib_wls_z_m"),
                    "code_bias_corr_m": _text(row, "code_bias_m"),
                    "gogps_weight": _fmt(weight, 12),
                    "gogps_q": _fmt(q, 12),
                    "visible": "1",
                }
            )

    doppler_by_epoch: dict[tuple[str, str], dict[str, str]] = {}
    for row in usable_rows:
        key = (_text(row, "week"), _text(row, "tow"))
        if key not in doppler_by_epoch:
            doppler_by_epoch[key] = row

    cov_scale = max(float(ekf_doppler_cov_scale), 1.0e-12)
    with doppler_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=DOPPLER_FIELDS)
        writer.writeheader()
        for (_week, _tow), row in sorted(doppler_by_epoch.items(), key=lambda item: (float(item[0][0]), float(item[0][1]))):
            epoch_std = _float(row, "doppler_velocity_std_mps", doppler_default_std_mps)
            sigma = max(float(doppler_default_std_mps), epoch_std, 1.0e-3)
            # The Python EKF multiplies this covariance by doppler_cov_scale.
            # Store the inverse-scaled value so the effective scalar variance
            # matches the C++ sigma convention for this diagnostic.
            cov_diag = sigma * sigma / cov_scale
            writer.writerow(
                {
                    "week": _text(row, "week"),
                    "tow": _text(row, "tow"),
                    "vx_ecef_mps": _text(row, "doppler_velocity_x_mps"),
                    "vy_ecef_mps": _text(row, "doppler_velocity_y_mps"),
                    "vz_ecef_mps": _text(row, "doppler_velocity_z_mps"),
                    "clock_drift_mps": _text(row, "doppler_clock_drift_mps"),
                    "cov_x": _fmt(cov_diag, 12),
                    "cov_y": _fmt(cov_diag, 12),
                    "cov_z": _fmt(cov_diag, 12),
                    "doppler_res_norm": _text(row, "doppler_residual_rms_mps"),
                    "used_sats": _text(row, "doppler_sat_count"),
                    "doppler_velocity_std_mps": _fmt(epoch_std, 9),
                }
            )

    summary = {
        "input": str(cpp_csv),
        "gnss_raw": str(gnss_out),
        "doppler": str(doppler_out),
        "input_rows": len(rows),
        "rows": len(usable_rows),
        "epochs": len(epoch_counts),
        "doppler_epochs": len(doppler_by_epoch),
        "doppler_default_std_mps": float(doppler_default_std_mps),
        "ekf_doppler_cov_scale": float(ekf_doppler_cov_scale),
        "negative_elevation_dropped": int(negative_elevation_dropped),
    }
    with summary_out.open("w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write(f"{key}={value}\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp-csv", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--doppler-default-std-mps", type=float, default=0.5)
    parser.add_argument("--ekf-doppler-cov-scale", type=float, default=25.0)
    args = parser.parse_args()

    summary = convert(args.cpp_csv, args.out_dir, args.doppler_default_std_mps, args.ekf_doppler_cov_scale)
    for key, value in summary.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
