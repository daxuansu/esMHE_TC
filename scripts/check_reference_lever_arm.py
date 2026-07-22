#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Check reference point consistency under official identity body_T_SPAN."""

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
from common.rotation import RotationUtils as RU  # noqa: E402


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
                euler = np.array(
                    [
                        math.radians(float(row["Roll (deg)"])),
                        math.radians(float(row["Pitch (deg)"])),
                        math.radians(float(row["Heading (deg)"])),
                    ],
                    dtype=float,
                )
                rows.append(
                    {
                        "tow": tow,
                        "blh": blh,
                        "ecef": Earth.blh2ecef(blh),
                        "euler": euler,
                        "cbn": RU.euler2matrix(euler),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    rows.sort(key=lambda item: item["tow"])
    return rows


def _nearest_reference(ref_rows: list[dict], tow: float, max_dt: float):
    tows = [row["tow"] for row in ref_rows]
    idx = bisect_left(tows, tow)
    candidates = []
    if idx < len(ref_rows):
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)
    if not candidates:
        return None, np.inf
    best_idx = min(candidates, key=lambda i: abs(ref_rows[i]["tow"] - tow))
    dt = abs(ref_rows[best_idx]["tow"] - tow)
    if dt > max_dt:
        return None, dt
    return ref_rows[best_idx], dt


def _load_wls_nav(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "tow": float(row["tow"]),
                    "ecef": np.array(
                        [float(row["x_ecef_m"]), float(row["y_ecef_m"]), float(row["z_ecef_m"])],
                        dtype=float,
                    ),
                }
            )
    return rows


def _blh_with_ned_offset(blh: np.ndarray, ned_offset: np.ndarray) -> np.ndarray:
    ecef = Earth.blh2ecef(blh) + Earth.cne(blh) @ np.asarray(ned_offset, dtype=float).reshape(3)
    return Earth.ecef2blh(ecef)


def _rms(values):
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.sqrt(np.mean(arr * arr)))


def _mean(values):
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.mean(arr))


def _max_abs(values):
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return np.nan
    return float(np.max(np.abs(arr)))


def _candidate_offsets(ref: dict) -> dict[str, np.ndarray]:
    return {
        "official_body_T_SPAN_identity": np.zeros(3),
    }


def main():
    parser = argparse.ArgumentParser(description="Check reference point consistency with official body_T_SPAN identity.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--wls-nav", default=os.path.join(PROJECT_DIR, "outputs", "wls_sequence", "nav_wls.csv"))
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_DIR, "outputs", "reference_lever_arm_check"))
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    args = parser.parse_args()

    cfg = _load_config(args.config)
    truth_path = _resolve_project_path(cfg["data"]["truth_path"])
    ref_rows = _load_reference(truth_path)
    wls_rows = _load_wls_nav(_resolve_project_path(args.wls_nav))

    errors = {}
    lever_norms = {}
    sample_rows = []
    for row in wls_rows:
        ref, dt = _nearest_reference(ref_rows, row["tow"], args.max_ref_dt)
        if ref is None:
            continue
        for name, offset_ned in _candidate_offsets(ref).items():
            target_blh = _blh_with_ned_offset(ref["blh"], offset_ned)
            err = Earth.global2local(target_blh, Earth.ecef2blh(row["ecef"]))
            errors.setdefault(name, {"n": [], "e": [], "d": [], "h": [], "3d": []})
            errors[name]["n"].append(float(err[0]))
            errors[name]["e"].append(float(err[1]))
            errors[name]["d"].append(float(err[2]))
            errors[name]["h"].append(float(np.linalg.norm(err[:2])))
            errors[name]["3d"].append(float(np.linalg.norm(err)))
            lever_norms.setdefault(name, []).append(float(np.linalg.norm(offset_ned)))
            if len(sample_rows) < 20:
                sample_rows.append(
                    {
                        "tow": f"{row['tow']:.3f}",
                        "candidate": name,
                        "offset_n_m": f"{offset_ned[0]:.6f}",
                        "offset_e_m": f"{offset_ned[1]:.6f}",
                        "offset_d_m": f"{offset_ned[2]:.6f}",
                        "err_n_m": f"{err[0]:.6f}",
                        "err_e_m": f"{err[1]:.6f}",
                        "err_d_m": f"{err[2]:.6f}",
                    }
                )

    rows = []
    for name, vals in errors.items():
        rows.append(
            {
                "candidate": name,
                "mean_lever_norm_m": _mean(lever_norms[name]),
                "err_n_rmse_m": _rms(vals["n"]),
                "err_e_rmse_m": _rms(vals["e"]),
                "err_d_rmse_m": _rms(vals["d"]),
                "err_h_rmse_m": _rms(vals["h"]),
                "err_3d_rmse_m": _rms(vals["3d"]),
                "err_h_mean_m": _mean(vals["h"]),
                "err_3d_mean_m": _mean(vals["3d"]),
                "err_h_max_m": _max_abs(vals["h"]),
                "err_3d_max_m": _max_abs(vals["3d"]),
            }
        )
    rows.sort(key=lambda item: item["err_3d_rmse_m"])

    os.makedirs(args.out_dir, exist_ok=True)
    summary_csv = os.path.join(args.out_dir, "lever_arm_error_summary.csv")
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        fields = list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    sample_csv = os.path.join(args.out_dir, "lever_arm_sample_errors.csv")
    with open(sample_csv, "w", encoding="utf-8", newline="") as f:
        fields = ["tow", "candidate", "offset_n_m", "offset_e_m", "offset_d_m", "err_n_m", "err_e_m", "err_d_m"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sample_rows)

    summary_txt = os.path.join(args.out_dir, "lever_arm_summary.txt")
    lines = [
        "[REFERENCE_LEVER_ARM_CHECK]",
        f"truth_path={truth_path}",
        f"wls_nav={_resolve_project_path(args.wls_nav)}",
        "official_body_T_SPAN=identity",
        "lever_body_m=[0.0, 0.0, 0.0]",
        "lever_norm_m=0.000000",
        "",
        "[TOP_CANDIDATES_BY_3D_RMSE]",
    ]
    for row in rows:
        lines.append(
            f"{row['candidate']}: 3d={row['err_3d_rmse_m']:.6f}m "
            f"h={row['err_h_rmse_m']:.6f}m d={row['err_d_rmse_m']:.6f}m"
        )
    lines.extend(["", "[OUTPUTS]", f"summary_csv={summary_csv}", f"sample_csv={sample_csv}"])
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[REFERENCE_LEVER_ARM_CHECK] summary={summary_txt}")
    for line in lines:
        if ": 3d=" in line:
            print(line)


if __name__ == "__main__":
    main()
