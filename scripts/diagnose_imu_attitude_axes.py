#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Diagnose IMU axis mapping and initial attitude consistency.

The stationary gravity closure for this mechanization is:

    Cbn * f_b + [0, 0, g] ~= 0

because the velocity update adds transformed specific force and gravity in NED.
Therefore, for a static segment:

    Cbn * f_b ~= [0, 0, -g]

This script tests the current axis mapping and a set of candidate mappings
against both the current RotationUtils attitude convention and a standard NED
body-to-nav ZYX convention.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from itertools import permutations, product

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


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


def _load_imu_csv(path: str) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", skip_header=1)


def _load_reference_first(path: str) -> dict:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        row = {str(k).strip(): v for k, v in next(reader).items()}
    return {
        "tow": float(row["GPS TOW (s)"]),
        "blh": np.array(
            [
                math.radians(float(row["Latitude (deg)"])),
                math.radians(float(row["Longitude (deg)"])),
                float(row["Altitude (m)"]),
            ],
            dtype=float,
        ),
        "rpy_deg": np.array(
            [float(row["Roll (deg)"]), float(row["Pitch (deg)"]), float(row["Heading (deg)"])],
            dtype=float,
        ),
    }


def _standard_cbn_from_rpy_deg(rpy_deg: np.ndarray) -> np.ndarray:
    """Standard body-to-NED DCM from roll, pitch, yaw/heading.

    This uses aerospace yaw-pitch-roll:
        Cbn = Rz(yaw) * Ry(pitch) * Rx(roll)
    where vectors transform from body frame to NED navigation frame.
    """
    roll, pitch, yaw = np.radians(np.asarray(rpy_deg, dtype=float).reshape(3))
    return Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=False).as_matrix()


def _current_axis_map() -> np.ndarray:
    return np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )


def _axis_map_name(M: np.ndarray) -> str:
    labels = ["raw_x", "raw_y", "raw_z"]
    parts = []
    for row in M:
        idx = int(np.argmax(np.abs(row)))
        sign = "+" if row[idx] > 0 else "-"
        parts.append(f"{sign}{labels[idx]}")
    return f"body=[{', '.join(parts)}]"


def _all_axis_maps():
    for perm in permutations(range(3)):
        for signs in product((-1.0, 1.0), repeat=3):
            M = np.zeros((3, 3), dtype=float)
            for i, j in enumerate(perm):
                M[i, j] = signs[i]
            if np.linalg.det(M) > 0.0:
                yield M


def _closure_metrics(Cbn: np.ndarray, axis_map: np.ndarray, raw_acc_mean: np.ndarray, g: float):
    fb = axis_map @ raw_acc_mean
    fn = Cbn @ fb
    residual = fn + np.array([0.0, 0.0, g], dtype=float)
    return {
        "fb": fb,
        "fn": fn,
        "residual": residual,
        "residual_norm": float(np.linalg.norm(residual)),
        "horizontal_norm": float(np.linalg.norm(residual[:2])),
        "vertical_residual": float(residual[2]),
        "fn_down": float(fn[2]),
    }


def _write_csv(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Diagnose IMU axis mapping and attitude initialization.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--duration-s", type=float, default=30.0)
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_DIR, "outputs", "imu_attitude_axes_diagnostic"))
    args = parser.parse_args()

    cfg = _load_config(args.config)
    imu_path = _resolve_project_path(cfg["data"]["imu_path"])
    ref_path = _resolve_project_path(cfg["data"]["truth_path"])
    imu = _load_imu_csv(imu_path)
    ref0 = _load_reference_first(ref_path)

    start_tow = float(imu[0, 2])
    mask = (imu[:, 2] >= start_tow) & (imu[:, 2] <= start_tow + args.duration_s)
    segment = imu[mask]
    raw_acc_mean = np.mean(segment[:, 3:6], axis=0)
    raw_acc_std = np.std(segment[:, 3:6], axis=0)
    raw_gyro_mean = np.mean(segment[:, 6:9], axis=0)
    raw_gyro_std = np.std(segment[:, 6:9], axis=0)

    cfg_rpy_deg = np.asarray(cfg["initial_state"]["attitude_rpy_deg"], dtype=float)
    ref_rpy_deg = ref0["rpy_deg"]
    g = Earth.gravity(ref0["blh"])

    attitude_defs = {
        "current_RotationUtils_config_rpy": RU.euler2matrix(np.radians(cfg_rpy_deg)),
        "standard_NED_config_rpy": _standard_cbn_from_rpy_deg(cfg_rpy_deg),
        "current_RotationUtils_ref_rpy": RU.euler2matrix(np.radians(ref_rpy_deg)),
        "standard_NED_ref_rpy": _standard_cbn_from_rpy_deg(ref_rpy_deg),
    }

    rows = []
    current_map = _current_axis_map()
    Cbn_ref = attitude_defs["standard_NED_ref_rpy"]
    mapped_acc_mean = current_map @ raw_acc_mean
    mapped_gyro_mean = current_map @ raw_gyro_mean
    expected_fb_static = Cbn_ref.T @ np.array([0.0, 0.0, -g], dtype=float)
    expected_wb_static = Cbn_ref.T @ Earth.iewn(ref0["blh"][0])
    acc_bias_static = mapped_acc_mean - expected_fb_static
    gyro_bias_static = mapped_gyro_mean - expected_wb_static
    for att_name, Cbn in attitude_defs.items():
        for map_name, M in [("current_loader_map", current_map)]:
            m = _closure_metrics(Cbn, M, raw_acc_mean, g)
            rows.append(
                {
                    "attitude": att_name,
                    "axis_map": map_name,
                    "axis_map_detail": _axis_map_name(M),
                    "residual_norm_mps2": f"{m['residual_norm']:.9f}",
                    "horizontal_residual_mps2": f"{m['horizontal_norm']:.9f}",
                    "vertical_residual_mps2": f"{m['vertical_residual']:.9f}",
                    "fn_x_mps2": f"{m['fn'][0]:.9f}",
                    "fn_y_mps2": f"{m['fn'][1]:.9f}",
                    "fn_z_mps2": f"{m['fn'][2]:.9f}",
                    "fb_x_mps2": f"{m['fb'][0]:.9f}",
                    "fb_y_mps2": f"{m['fb'][1]:.9f}",
                    "fb_z_mps2": f"{m['fb'][2]:.9f}",
                }
            )

    search_rows = []
    for att_name, Cbn in attitude_defs.items():
        ranked = []
        for M in _all_axis_maps():
            m = _closure_metrics(Cbn, M, raw_acc_mean, g)
            ranked.append((m["residual_norm"], M, m))
        ranked.sort(key=lambda item: item[0])
        for rank, (_score, M, m) in enumerate(ranked[:12], start=1):
            search_rows.append(
                {
                    "rank": rank,
                    "attitude": att_name,
                    "axis_map_detail": _axis_map_name(M),
                    "det": f"{np.linalg.det(M):.1f}",
                    "residual_norm_mps2": f"{m['residual_norm']:.9f}",
                    "horizontal_residual_mps2": f"{m['horizontal_norm']:.9f}",
                    "vertical_residual_mps2": f"{m['vertical_residual']:.9f}",
                    "fn_x_mps2": f"{m['fn'][0]:.9f}",
                    "fn_y_mps2": f"{m['fn'][1]:.9f}",
                    "fn_z_mps2": f"{m['fn'][2]:.9f}",
                }
            )

    os.makedirs(args.out_dir, exist_ok=True)
    closure_csv = os.path.join(args.out_dir, "gravity_closure_current.csv")
    search_csv = os.path.join(args.out_dir, "axis_map_search.csv")
    summary_path = os.path.join(args.out_dir, "imu_attitude_axes_summary.txt")
    _write_csv(closure_csv, rows, list(rows[0].keys()))
    _write_csv(search_csv, search_rows, list(search_rows[0].keys()))

    lines = [
        "[IMU_ATTITUDE_AXES_DIAGNOSTIC]",
        f"imu_path={imu_path}",
        f"reference_path={ref_path}",
        f"segment_start_tow={start_tow:.6f}",
        f"segment_duration_s={args.duration_s:.3f}",
        f"samples={segment.shape[0]}",
        f"raw_acc_mean_mps2={raw_acc_mean.tolist()}",
        f"raw_acc_std_mps2={raw_acc_std.tolist()}",
        f"raw_acc_norm_mps2={float(np.linalg.norm(raw_acc_mean)):.9f}",
        f"raw_gyro_mean_radps={raw_gyro_mean.tolist()}",
        f"raw_gyro_std_radps={raw_gyro_std.tolist()}",
        f"gravity_mps2={g:.9f}",
        f"current_mapped_acc_mean_mps2={mapped_acc_mean.tolist()}",
        f"expected_static_specific_force_body_mps2={expected_fb_static.tolist()}",
        f"estimated_acc_bias_from_static_mps2={acc_bias_static.tolist()}",
        f"estimated_acc_bias_norm_mps2={float(np.linalg.norm(acc_bias_static)):.9f}",
        f"current_mapped_gyro_mean_radps={mapped_gyro_mean.tolist()}",
        f"expected_static_body_rate_radps={expected_wb_static.tolist()}",
        f"estimated_gyro_bias_from_static_radps={gyro_bias_static.tolist()}",
        f"estimated_gyro_bias_dph={(np.degrees(gyro_bias_static) * 3600.0).tolist()}",
        f"estimated_gyro_bias_norm_radps={float(np.linalg.norm(gyro_bias_static)):.9f}",
        f"config_rpy_deg={cfg_rpy_deg.tolist()}",
        f"reference_first_rpy_deg={ref_rpy_deg.tolist()}",
        "",
        "[CURRENT_LOADER_MAP_RESULTS]",
    ]
    for row in rows:
        lines.append(
            f"{row['attitude']} {row['axis_map_detail']} "
            f"residual_norm={row['residual_norm_mps2']} "
            f"horizontal={row['horizontal_residual_mps2']} "
            f"vertical={row['vertical_residual_mps2']} "
            f"fn=({row['fn_x_mps2']},{row['fn_y_mps2']},{row['fn_z_mps2']})"
        )
    lines.append("")
    lines.append("[BEST_AXIS_MAPS]")
    for row in search_rows:
        if int(row["rank"]) <= 3:
            lines.append(
                f"rank={row['rank']} {row['attitude']} {row['axis_map_detail']} "
                f"residual_norm={row['residual_norm_mps2']} "
                f"horizontal={row['horizontal_residual_mps2']} vertical={row['vertical_residual_mps2']} "
                f"fn=({row['fn_x_mps2']},{row['fn_y_mps2']},{row['fn_z_mps2']})"
            )
    lines.extend(["", "[OUTPUTS]", f"closure_csv={closure_csv}", f"axis_search_csv={search_csv}"])
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
