#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Convert the Tokyo ROS-package-style dataset into this repo's TC input format.

Generated files per scene:
    data/Tokyo/<scene>/imu.txt
    data/Tokyo/<scene>/reference.csv
    data/Tokyo/<scene>/xsens_imu_param.yaml
    data/Tokyo/<scene>/gnss_preprocessed/gnss_raw.csv
    data/Tokyo/<scene>/gnss_preprocessed/doppler_velocity.csv
    config/tc_gins_tokyo_<scene>.yaml

The original Tokyo files are left untouched.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml


PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.earth import Earth  # noqa: E402


TOKYO_ROOT = PROJECT_DIR / "data" / "Tokyo_Data"
PROCESSED_ROOT = PROJECT_DIR / "data" / "Tokyo"


def _load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [{str(k).strip(): v for k, v in row.items()} for row in csv.DictReader(f)]


def _float(row: dict, key: str) -> float:
    return float(row[key])


def _write_imu_txt(src_path: Path, dst_path: Path) -> float:
    rows = _load_csv(src_path)
    if len(rows) < 2:
        raise RuntimeError(f"Not enough IMU rows: {src_path}")

    tows = np.asarray([_float(row, "GPS TOW (s)") for row in rows], dtype=float)
    dt = np.diff(tows)
    valid_dt = dt[(dt > 0.0) & np.isfinite(dt)]
    nominal_dt = float(np.median(valid_dt)) if valid_dt.size else 0.02
    imu_rate_hz = float(round(1.0 / nominal_dt)) if nominal_dt > 0 else 50.0

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with dst_path.open("w", encoding="utf-8", newline="\n") as f:
        for i, row in enumerate(rows):
            tow = _float(row, "GPS TOW (s)")
            if i == 0:
                step_dt = nominal_dt
            else:
                step_dt = tow - tows[i - 1]
                if not np.isfinite(step_dt) or step_dt <= 0.0 or step_dt > 1.0:
                    step_dt = nominal_dt
            acc = np.array(
                [
                    _float(row, "Acceleration X (m/s^2)"),
                    _float(row, "Acceleration Y (m/s^2)"),
                    _float(row, "Acceleration Z (m/s^2)"),
                ],
                dtype=float,
            )
            gyro = np.array(
                [
                    _float(row, "Angular rate X (rad/s)"),
                    _float(row, "Angular rate Y (rad/s)"),
                    _float(row, "Angular rate Z (rad/s)"),
                ],
                dtype=float,
            )
            dtheta = gyro * step_dt
            dvel = acc * step_dt
            f.write(
                f"{tow:.9f} "
                f"{dtheta[0]:.12e} {dtheta[1]:.12e} {dtheta[2]:.12e} "
                f"{dvel[0]:.12e} {dvel[1]:.12e} {dvel[2]:.12e}\n"
            )
    return imu_rate_hz


def _ecef_velocity_to_ned(blh_rad: np.ndarray, vel_ecef: np.ndarray) -> np.ndarray:
    return Earth.cne(blh_rad).T @ np.asarray(vel_ecef, dtype=float).reshape(3)


def _write_reference_csv(src_path: Path, dst_path: Path) -> dict:
    rows = _load_csv(src_path)
    if not rows:
        raise RuntimeError(f"No reference rows: {src_path}")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "ROS Time (s)",
        "GPS Week",
        "GPS TOW (s)",
        "Latitude (deg)",
        "Longitude (deg)",
        "Altitude (m)",
        "East Velocity (m/s)",
        "North Velocity (m/s)",
        "Up Velocity (m/s)",
        "Roll (deg)",
        "Pitch (deg)",
        "Heading (deg)",
    ]
    with dst_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            lat = _float(row, "Latitude (deg)")
            lon = _float(row, "Longitude (deg)")
            h = _float(row, "Ellipsoid Height (m)")
            blh = np.array([math.radians(lat), math.radians(lon), h], dtype=float)
            vel_ecef = np.array(
                [_float(row, "Velocity X (m/s)"), _float(row, "Velocity Y (m/s)"), _float(row, "Velocity Z (m/s)")],
                dtype=float,
            )
            vel_ned = _ecef_velocity_to_ned(blh, vel_ecef)
            writer.writerow(
                {
                    "ROS Time (s)": f"{_float(row, 'GPS TOW (s)'):.9f}",
                    "GPS Week": int(round(_float(row, "GPS Week"))),
                    "GPS TOW (s)": f"{_float(row, 'GPS TOW (s)'):.9f}",
                    "Latitude (deg)": f"{lat:.12f}",
                    "Longitude (deg)": f"{lon:.12f}",
                    "Altitude (m)": f"{h:.6f}",
                    "East Velocity (m/s)": f"{vel_ned[1]:.9f}",
                    "North Velocity (m/s)": f"{vel_ned[0]:.9f}",
                    "Up Velocity (m/s)": f"{-vel_ned[2]:.9f}",
                    "Roll (deg)": f"{_float(row, 'Roll (deg)'):.9f}",
                    "Pitch (deg)": f"{_float(row, 'Pitch (deg)'):.9f}",
                    "Heading (deg)": f"{_float(row, 'Heading (deg)'):.9f}",
                }
            )

    first = rows[0]
    last = rows[-1]
    return {
        "start_tow": _float(first, "GPS TOW (s)"),
        "end_tow": _float(last, "GPS TOW (s)"),
        "initial_blh_deg_m": [
            _float(first, "Latitude (deg)"),
            _float(first, "Longitude (deg)"),
            _float(first, "Ellipsoid Height (m)"),
        ],
        "initial_velocity_ned": _ecef_velocity_to_ned(
            np.array(
                [
                    math.radians(_float(first, "Latitude (deg)")),
                    math.radians(_float(first, "Longitude (deg)")),
                    _float(first, "Ellipsoid Height (m)"),
                ],
                dtype=float,
            ),
            np.array(
                [
                    _float(first, "Velocity X (m/s)"),
                    _float(first, "Velocity Y (m/s)"),
                    _float(first, "Velocity Z (m/s)"),
                ],
                dtype=float,
            ),
        ).tolist(),
        "initial_attitude_rpy_deg": [
            _float(first, "Roll (deg)"),
            _float(first, "Pitch (deg)"),
            _float(first, "Heading (deg)"),
        ],
    }


def _write_imu_param(path: Path) -> None:
    """Write explicit IMU noise defaults for Tokyo.

    These are conservative Xsens-like placeholders. They are separated from the
    HK config so the TC branch does not accidentally reuse a loose-coupled file.
    """
    text = """%YAML:1.0
---
gyr_n: 7.5e-03
gyr_n: 7.5e-03
gyr_n: 7.5e-03
gyr_n: 7.5e-03
gyr_w: 8.5e-05
gyr_w: 8.5e-05
gyr_w: 8.5e-05
gyr_w: 8.5e-05
acc_n: 8.0e-03
acc_n: 8.0e-03
acc_n: 8.0e-03
acc_n: 8.0e-03
acc_w: 1.2e-04
acc_w: 1.2e-04
acc_w: 1.2e-04
acc_w: 1.2e-04
"""
    path.write_text(text, encoding="utf-8")


def _run_gnss_export(scene_dir: Path, processed_dir: Path, reference_csv: Path, obs_name: str, systems: list[str]) -> None:
    out_dir = processed_dir / "gnss_preprocessed"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(PROJECT_DIR / "scripts" / "export_pyrtklib_preprocessed_gnss.py"),
        "--obs",
        str(scene_dir / obs_name),
        "--nav",
        str(scene_dir / "base.nav"),
        "--output-dir",
        str(out_dir),
        "--reference-csv",
        str(reference_csv),
        "--systems",
        *systems,
    ]
    subprocess.run(cmd, cwd=str(PROJECT_DIR), check=True)


def _write_config(scene: str, processed_dir: Path, info: dict, imu_rate_hz: float) -> Path:
    scene_l = scene.lower()
    cfg = {
        "project": {
            "name": f"TC_GNSS_INS_Tokyo_{scene}",
            "description": "Tokyo tightly-coupled GNSS/INS converted dataset.",
        },
        "data": {
            "imu_path": f"./data/Tokyo/{scene}/imu.txt",
            "truth_path": f"./data/Tokyo/{scene}/reference.csv",
            "gnss_raw_path": f"./data/Tokyo/{scene}/gnss_preprocessed/gnss_raw.csv",
            "doppler_path": f"./data/Tokyo/{scene}/gnss_preprocessed/doppler_velocity.csv",
            "imu_param_path": f"./data/Tokyo/{scene}/xsens_imu_param.yaml",
            "output_dir": "./outputs",
        },
        "process": {
            "start_time": float(info["start_tow"]),
            "end_time": float(info["end_tow"]),
            "imu_rate_hz": int(round(imu_rate_hz)),
        },
        "initial_state": {
            "position_blh_deg_m": [float(x) for x in info["initial_blh_deg_m"]],
            "velocity_ned_mps": [float(x) for x in info["initial_velocity_ned"]],
            "attitude_rpy_deg": [float(x) for x in info["initial_attitude_rpy_deg"]],
            "gyro_bias_dph": [0.0, 0.0, 0.0],
            "acc_bias_mgal": [0.0, 0.0, 0.0],
        },
        "initial_std": {
            "position_ned_m": [30.0, 30.0, 30.0],
            "velocity_ned_mps": [1.0, 1.0, 1.0],
            "attitude_rpy_deg": [5.0, 5.0, 10.0],
            "gyro_bias_dph": [50.0, 50.0, 50.0],
            "acc_bias_mgal": [250.0, 250.0, 250.0],
            "clock_bias_gps_m": 1000000.0,
            "clock_bias_bds_m": 1000000.0,
            "clock_drift_gps_mps": 100.0,
            "clock_drift_bds_mps": 100.0,
        },
        "imu": {
            "use_official_yaml": True,
            "lever_arm_b_m": [0.0, 0.0, 0.0],
        },
        "gnss": {
            "systems": ["G", "C"],
            "min_sats": 5,
            "weight_model": "gogps_elevation_snr",
            "use_preprocessed": True,
            "use_doppler": True,
            "init_from_wls": True,
        },
        "filter": {
            "mode": "TC_EKF",
            "use_imu_scale_state": False,
            "use_clock_drift_state": False,
        },
    }
    path = PROJECT_DIR / "config" / f"tc_gins_tokyo_{scene_l}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return path


def prepare_tokyo(scene: str, receiver: str, systems: list[str], skip_gnss_export: bool = False) -> dict:
    scene_dir = TOKYO_ROOT / scene
    if not scene_dir.exists():
        raise RuntimeError(f"Tokyo scene not found: {scene_dir}")
    obs_name = f"rover_{receiver}.obs"
    for name in ("imu.csv", "reference.csv", "base.nav", obs_name):
        path = scene_dir / name
        if not path.exists():
            raise RuntimeError(f"Required file missing: {path}")

    processed_dir = PROCESSED_ROOT / scene
    processed_dir.mkdir(parents=True, exist_ok=True)
    imu_rate_hz = _write_imu_txt(scene_dir / "imu.csv", processed_dir / "imu.txt")
    info = _write_reference_csv(scene_dir / "reference.csv", processed_dir / "reference.csv")
    _write_imu_param(processed_dir / "xsens_imu_param.yaml")
    if not skip_gnss_export:
        _run_gnss_export(scene_dir, processed_dir, processed_dir / "reference.csv", obs_name, systems)
    cfg_path = _write_config(scene, processed_dir, info, imu_rate_hz)
    return {
        "scene": scene,
        "receiver": receiver,
        "processed_dir": str(processed_dir),
        "config": str(cfg_path),
        "imu_rate_hz": int(round(imu_rate_hz)),
        "start_tow": info["start_tow"],
        "end_tow": info["end_tow"],
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare Tokyo dataset for current TC-GNSS/INS scripts.")
    parser.add_argument("--scene", choices=("Odaiba", "Shinjuku"), default="Odaiba")
    parser.add_argument("--receiver", choices=("trimble", "ublox"), default="trimble")
    parser.add_argument("--systems", nargs="+", default=["G", "C"])
    parser.add_argument("--skip-gnss-export", action="store_true")
    args = parser.parse_args()
    summary = prepare_tokyo(args.scene, args.receiver, args.systems, skip_gnss_export=args.skip_gnss_export)
    print("[TOKYO_PREPARED]")
    for key, value in summary.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
