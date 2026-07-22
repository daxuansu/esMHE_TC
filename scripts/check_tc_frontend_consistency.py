#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Consistency checks for the GraphGNSSLib-style TC GNSS frontend.

This script validates the preprocessed CSV files before they are consumed by
EKF/MHE.  It intentionally stays outside the filter/optimizer loop.

Checks:
* GPS+BDS single-epoch WLS using the same 5-state model as GraphGNSSLib:
  [ECEF x, y, z, GPS clock bias, BDS clock bias].
* Post-fit pseudorange residual statistics.
* Doppler ECEF velocity against reference velocity.
* Diagnostic flags for weak satellite geometry / Doppler outliers.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import defaultdict

import numpy as np


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common.earth import Earth  # noqa: E402


def _load_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _float(row, key, default=np.nan):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _int(row, key, default=0):
    try:
        return int(float(row.get(key, default)))
    except (TypeError, ValueError):
        return default


def _group_by_tow(rows):
    groups = defaultdict(list)
    for row in rows:
        tow = round(_float(row, "tow"), 3)
        groups[tow].append(row)
    return dict(sorted(groups.items()))


def _load_reference(path):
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
                # reference.csv stores East, North, Up; convert to ECEF.
                enu_vel = np.array(
                    [
                        float(row["East Velocity (m/s)"]),
                        float(row["North Velocity (m/s)"]),
                        float(row["Up Velocity (m/s)"]),
                    ],
                    dtype=float,
                )
                ned_vel = np.array([enu_vel[1], enu_vel[0], -enu_vel[2]], dtype=float)
                ecef_vel = Earth.cne(blh) @ ned_vel
                rows.append(
                    {
                        "tow": tow,
                        "blh": blh,
                        "ecef": Earth.blh2ecef(blh),
                        "ecef_vel": ecef_vel,
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def _nearest_reference(ref_rows, tow, max_dt):
    if not ref_rows:
        return None, float("inf")
    tows = np.asarray([row["tow"] for row in ref_rows], dtype=float)
    idx = int(np.argmin(np.abs(tows - tow)))
    dt = abs(float(tows[idx]) - float(tow))
    if dt > max_dt:
        return None, dt
    return ref_rows[idx], dt


def _sagnac_m(sat_xyz, rec_xyz):
    omega_e = 7.2921151467e-5
    c = 299792458.0
    return omega_e * (sat_xyz[0] * rec_xyz[1] - sat_xyz[1] * rec_xyz[0]) / c


def _is_gps(sys_name):
    return sys_name in ("G", "GPS")


def _is_bds(sys_name):
    return sys_name in ("C", "BeiDou", "BDS")


def _official_wls_epoch(rows, mode="combined", max_iter=10, tol=1.0e-4):
    usable = []
    for row in rows:
        if _int(row, "visible", 1) == 0:
            continue
        sys_name = row.get("sys", "")
        if not (_is_gps(sys_name) or _is_bds(sys_name)):
            continue
        if mode == "gps_only" and not _is_gps(sys_name):
            continue
        if mode == "bds_only" and not _is_bds(sys_name):
            continue
        sat_xyz = np.array([_float(row, "sat_x_m"), _float(row, "sat_y_m"), _float(row, "sat_z_m")], dtype=float)
        pr = _float(row, "pseudorange_corr_m")
        weight = _float(row, "gogps_weight", 1.0)
        if not (np.all(np.isfinite(sat_xyz)) and np.isfinite(pr) and np.isfinite(weight) and weight > 0.0):
            continue
        usable.append((row, sys_name, sat_xyz, pr, weight))

    state_dim = 5 if mode == "combined" else 4
    if len(usable) < state_dim:
        return None

    x = np.zeros(state_dim, dtype=float)
    last_h = None
    last_w = None
    for iteration in range(max_iter):
        H = []
        y = []
        w = []
        for _row, sys_name, sat_xyz, pr, weight in usable:
            diff = x[:3] - sat_xyz
            rho = float(np.linalg.norm(diff))
            if rho <= 1.0:
                continue
            pred = rho + _sagnac_m(sat_xyz, x[:3])
            h = np.zeros(state_dim, dtype=float)
            h[:3] = diff / rho
            if mode != "combined":
                pred += x[3]
                h[3] = 1.0
            elif _is_gps(sys_name):
                pred += x[3]
                h[3] = 1.0
            else:
                pred += x[4]
                h[4] = 1.0
            H.append(h)
            y.append(pr - pred)
            w.append(weight)
        if len(H) < state_dim:
            return None
        H = np.asarray(H, dtype=float)
        y = np.asarray(y, dtype=float)
        w = np.sqrt(np.asarray(w, dtype=float))
        try:
            dx, *_ = np.linalg.lstsq(H * w[:, None], y * w, rcond=None)
        except np.linalg.LinAlgError:
            return None
        x += dx
        last_h = H
        last_w = w
        if np.linalg.norm(dx[:3]) < tol:
            break

    post = []
    residuals = []
    for row, sys_name, sat_xyz, pr, weight in usable:
        rho = float(np.linalg.norm(x[:3] - sat_xyz))
        if mode != "combined":
            clock = x[3]
        else:
            clock = x[3] if _is_gps(sys_name) else x[4]
        pred = rho + _sagnac_m(sat_xyz, x[:3]) + clock
        resid = pr - pred
        post.append(resid)
        residuals.append(
            {
                "sys": "G" if _is_gps(sys_name) else "C",
                "prn": _int(row, "prn"),
                "sat_no": _int(row, "sat_no"),
                "residual_m": float(resid),
                "abs_residual_m": float(abs(resid)),
                "weight": float(weight),
                "snr_dbhz": _float(row, "snr_dbhz"),
                "elevation_deg": _float(row, "elevation_deg"),
                "pseudorange_corr_m": pr,
            }
        )
    post = np.asarray(post, dtype=float)
    try:
        cov = np.linalg.pinv((last_h * last_w[:, None]).T @ (last_h * last_w[:, None]))
        cond = float(np.linalg.cond((last_h * last_w[:, None]).T @ (last_h * last_w[:, None])))
    except Exception:
        cov = np.full((5, 5), np.nan)
        cond = float("nan")
    return {
        "xyz": x[:3].copy(),
        "clock_gps_m": float(x[3]),
        "clock_bds_m": float(x[4]) if mode == "combined" else float("nan"),
        "num_sats": len(usable),
        "num_gps": sum(1 for item in usable if _is_gps(item[1])),
        "num_bds": sum(1 for item in usable if _is_bds(item[1])),
        "iterations": iteration + 1,
        "postfit_rms_m": float(np.sqrt(np.mean(post**2))),
        "postfit_max_abs_m": float(np.max(np.abs(post))),
        "residuals": residuals,
        "cov_x": float(cov[0, 0]),
        "cov_y": float(cov[1, 1]),
        "cov_z": float(cov[2, 2]),
        "normal_cond": cond,
    }


def _stats(values):
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return "count=0"
    return f"count={arr.size}, min={np.min(arr):.6f}, mean={np.mean(arr):.6f}, max={np.max(arr):.6f}, rms={np.sqrt(np.mean(arr**2)):.6f}"


def _top_sat_residual_summary(rows, top_n=5):
    ranked = sorted(rows, key=lambda r: _float(r, "abs_residual_m"), reverse=True)[:top_n]
    parts = []
    for row in ranked:
        parts.append(
            f"tow={row['tow']} {row['sys']}{int(_float(row, 'prn')):02d} "
            f"abs={_float(row, 'abs_residual_m'):.2f}m "
            f"el={_float(row, 'elevation_deg'):.1f}deg snr={_float(row, 'snr_dbhz'):.1f}"
        )
    return "; ".join(parts)


def run_check(args):
    os.makedirs(args.outdir, exist_ok=True)
    gnss_rows = _load_csv(args.gnss_raw)
    doppler_rows = _load_csv(args.doppler)
    ref_rows = _load_reference(args.reference)
    gnss_groups = _group_by_tow(gnss_rows)
    doppler_by_tow = {round(_float(row, "tow"), 3): row for row in doppler_rows}

    wls_rows_by_mode = {"combined": [], "gps_only": [], "bds_only": []}
    residual_rows = []
    dop_rows = []
    failed_wls_by_mode = {"combined": 0, "gps_only": 0, "bds_only": 0}
    no_ref = 0

    for tow, rows in gnss_groups.items():
        ref, ref_dt = _nearest_reference(ref_rows, tow, args.max_ref_dt)
        if ref is None:
            no_ref += 1
            continue
        for mode in ("combined", "gps_only", "bds_only"):
            wls = _official_wls_epoch(rows, mode=mode)
            if wls is None:
                failed_wls_by_mode[mode] += 1
                continue
            est_blh = Earth.ecef2blh(wls["xyz"])
            local_err = Earth.global2local(ref["blh"], est_blh)
            h_err = float(np.linalg.norm(local_err[:2]))
            v_err = float(abs(local_err[2]))
            err3 = float(np.linalg.norm(local_err))
            wls_rows_by_mode[mode].append(
                {
                    "tow": f"{tow:.3f}",
                    "mode": mode,
                    "ref_dt_s": f"{ref_dt:.6f}",
                    "num_sats": wls["num_sats"],
                    "num_gps": wls["num_gps"],
                    "num_bds": wls["num_bds"],
                    "iterations": wls["iterations"],
                    "ecef_x": f"{wls['xyz'][0]:.6f}",
                    "ecef_y": f"{wls['xyz'][1]:.6f}",
                    "ecef_z": f"{wls['xyz'][2]:.6f}",
                    "clock_gps_m": f"{wls['clock_gps_m']:.6f}",
                    "clock_bds_m": f"{wls['clock_bds_m']:.6f}",
                    "postfit_rms_m": f"{wls['postfit_rms_m']:.6f}",
                    "postfit_max_abs_m": f"{wls['postfit_max_abs_m']:.6f}",
                    "err_n_m": f"{local_err[0]:.6f}",
                    "err_e_m": f"{local_err[1]:.6f}",
                    "err_d_m": f"{local_err[2]:.6f}",
                    "horizontal_error_m": f"{h_err:.6f}",
                    "vertical_error_m": f"{v_err:.6f}",
                    "error_3d_m": f"{err3:.6f}",
                    "cov_x": f"{wls['cov_x']:.6f}",
                    "cov_y": f"{wls['cov_y']:.6f}",
                    "cov_z": f"{wls['cov_z']:.6f}",
                    "normal_cond": f"{wls['normal_cond']:.6f}",
                }
            )
            for residual in wls["residuals"]:
                residual_rows.append(
                    {
                        "tow": f"{tow:.3f}",
                        "mode": mode,
                        "sys": residual["sys"],
                        "prn": residual["prn"],
                        "sat_no": residual["sat_no"],
                        "residual_m": f"{residual['residual_m']:.6f}",
                        "abs_residual_m": f"{residual['abs_residual_m']:.6f}",
                        "weight": f"{residual['weight']:.12f}",
                        "snr_dbhz": f"{residual['snr_dbhz']:.3f}",
                        "elevation_deg": f"{residual['elevation_deg']:.6f}",
                        "pseudorange_corr_m": f"{residual['pseudorange_corr_m']:.6f}",
                    }
                )

        dop = doppler_by_tow.get(tow)
        if dop is not None:
            vel = np.array([_float(dop, "vx_ecef_mps"), _float(dop, "vy_ecef_mps"), _float(dop, "vz_ecef_mps")], dtype=float)
            vel_err = vel - ref["ecef_vel"]
            speed = float(np.linalg.norm(vel))
            vel_err_norm = float(np.linalg.norm(vel_err))
            dop_rows.append(
                {
                    "tow": f"{tow:.3f}",
                    "ref_dt_s": f"{ref_dt:.6f}",
                    "used_sats": _int(dop, "used_sats"),
                    "speed_mps": f"{speed:.6f}",
                    "vel_err_x_mps": f"{vel_err[0]:.6f}",
                    "vel_err_y_mps": f"{vel_err[1]:.6f}",
                    "vel_err_z_mps": f"{vel_err[2]:.6f}",
                    "vel_err_norm_mps": f"{vel_err_norm:.6f}",
                    "doppler_res_norm": f"{_float(dop, 'doppler_res_norm'):.6f}",
                    "cov_x": f"{_float(dop, 'cov_x'):.6f}",
                    "cov_y": f"{_float(dop, 'cov_y'):.6f}",
                    "cov_z": f"{_float(dop, 'cov_z'):.6f}",
                    "flag_low_sats": int(_int(dop, "used_sats") < args.min_doppler_sats),
                    "flag_speed": int(speed > args.max_speed),
                    "flag_vel_err": int(vel_err_norm > args.max_vel_error),
                }
            )

    wls_csv_by_mode = {
        mode: os.path.join(args.outdir, f"frontend_wls_{mode}_consistency.csv")
        for mode in wls_rows_by_mode
    }
    residual_csv = os.path.join(args.outdir, "frontend_wls_satellite_residuals.csv")
    dop_csv = os.path.join(args.outdir, "frontend_doppler_consistency.csv")
    for mode, wls_rows in wls_rows_by_mode.items():
        if wls_rows:
            with open(wls_csv_by_mode[mode], "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(wls_rows[0].keys()))
                writer.writeheader()
                writer.writerows(wls_rows)
    if residual_rows:
        with open(residual_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(residual_rows[0].keys()))
            writer.writeheader()
            writer.writerows(residual_rows)
    if dop_rows:
        with open(dop_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dop_rows[0].keys()))
            writer.writeheader()
            writer.writerows(dop_rows)

    report = ["[TC_FRONTEND_CONSISTENCY]"]
    report.append(f"gnss_raw={args.gnss_raw}")
    report.append(f"doppler={args.doppler}")
    report.append(f"reference={args.reference}")
    report.append(f"gnss_epochs={len(gnss_groups)}")
    for mode, wls_rows in wls_rows_by_mode.items():
        report.append(f"reference_overlap_wls_{mode}_epochs={len(wls_rows)}")
    report.append(f"reference_overlap_doppler_epochs={len(dop_rows)}")
    report.append(f"no_reference_epochs={no_ref}")
    for mode, failed_wls in failed_wls_by_mode.items():
        report.append(f"failed_wls_{mode}_epochs={failed_wls}")
    for mode, wls_rows in wls_rows_by_mode.items():
        if wls_rows:
            report.append(f"wls_{mode}_horizontal_error_m: " + _stats([_float(r, "horizontal_error_m") for r in wls_rows]))
            report.append(f"wls_{mode}_vertical_error_m: " + _stats([_float(r, "vertical_error_m") for r in wls_rows]))
            report.append(f"wls_{mode}_3d_error_m: " + _stats([_float(r, "error_3d_m") for r in wls_rows]))
            report.append(f"wls_{mode}_postfit_rms_m: " + _stats([_float(r, "postfit_rms_m") for r in wls_rows]))
            report.append(f"wls_{mode}_num_sats: " + _stats([_float(r, "num_sats") for r in wls_rows]))
            report.append(f"wls_{mode}_normal_cond: " + _stats([_float(r, "normal_cond") for r in wls_rows]))
    if residual_rows:
        for mode in ("combined", "gps_only", "bds_only"):
            rows_m = [r for r in residual_rows if r["mode"] == mode]
            if rows_m:
                report.append(f"wls_{mode}_sat_abs_residual_m: " + _stats([_float(r, "abs_residual_m") for r in rows_m]))
                report.append(f"wls_{mode}_sat_residual_top5: " + _top_sat_residual_summary(rows_m, top_n=5))
    if dop_rows:
        report.append("doppler_speed_mps: " + _stats([_float(r, "speed_mps") for r in dop_rows]))
        report.append("doppler_vel_err_norm_mps: " + _stats([_float(r, "vel_err_norm_mps") for r in dop_rows]))
        report.append("doppler_res_norm: " + _stats([_float(r, "doppler_res_norm") for r in dop_rows]))
        report.append(f"doppler_low_sats_count={sum(_int(r, 'flag_low_sats') for r in dop_rows)}")
        report.append(f"doppler_speed_outlier_count={sum(_int(r, 'flag_speed') for r in dop_rows)}")
        report.append(f"doppler_vel_error_outlier_count={sum(_int(r, 'flag_vel_err') for r in dop_rows)}")
    for mode, path in wls_csv_by_mode.items():
        report.append(f"wls_{mode}_csv={path}")
    report.append(f"wls_satellite_residual_csv={residual_csv}")
    report.append(f"doppler_csv={dop_csv}")

    report_path = os.path.join(args.outdir, "frontend_consistency_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report))
    return report_path


def main():
    parser = argparse.ArgumentParser(description="Check TC GNSS frontend consistency against reference trajectory.")
    parser.add_argument("--gnss-raw", default=os.path.join(PROJECT_DIR, "data", "gnss_preprocessed", "gnss_raw.csv"))
    parser.add_argument("--doppler", default=os.path.join(PROJECT_DIR, "data", "gnss_preprocessed", "doppler_velocity.csv"))
    parser.add_argument(
        "--reference",
        default=os.path.join(
            PROJECT_DIR,
            "data",
            "UrbanNav-HK-Data20190428",
            "IMU-Reference UrbanNav-HK-Data20190428",
            "reference.csv",
        ),
    )
    parser.add_argument("--outdir", default=os.path.join(PROJECT_DIR, "outputs", "tc_frontend_consistency"))
    parser.add_argument("--max-ref-dt", type=float, default=0.55)
    parser.add_argument("--min-doppler-sats", type=int, default=6)
    parser.add_argument("--max-speed", type=float, default=80.0)
    parser.add_argument("--max-vel-error", type=float, default=20.0)
    args = parser.parse_args()
    run_check(args)


if __name__ == "__main__":
    main()
