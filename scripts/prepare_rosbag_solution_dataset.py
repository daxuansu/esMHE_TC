#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Convert a ROS bag with solved GNSS/INS topics to repo-friendly CSV files.

This converter is for bags that contain solved topics such as:
    /imu/data
    /navsat/fix
    /novatel_data/bestpos
    /novatel_data/inspvax

It does not fabricate tightly-coupled pseudorange measurements.  If the bag
does not contain raw per-satellite observations, the generated dataset cannot
be used by the current TC pseudorange factor directly.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from rosbags.highlevel import AnyReader


PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.earth import Earth  # noqa: E402


GPS_UNIX_EPOCH = 315964800
GPS_UTC_LEAP_SECONDS = 18


def _unix_to_gps_week_tow(unix_time_s: float) -> tuple[int, float]:
    gps_s = float(unix_time_s) - GPS_UNIX_EPOCH + GPS_UTC_LEAP_SECONDS
    week = int(math.floor(gps_s / 604800.0))
    tow = gps_s - week * 604800.0
    return week, tow


def _stamp_to_unix(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9


def _common_header_week_tow(header) -> tuple[int, float]:
    week = int(getattr(header, "gps_week"))
    sec = float(getattr(header, "gps_week_seconds"))
    if sec > 604800.0:
        sec *= 1.0e-3
    return week, sec


def _open_bag_path(archive_or_bag: Path, out_dir: Path) -> Path:
    if archive_or_bag.suffix == ".bag":
        return archive_or_bag
    if archive_or_bag.name.endswith(".bag.tar.gz"):
        sibling_bag = archive_or_bag.with_name(archive_or_bag.name.replace(".tar.gz", ""))
        if sibling_bag.exists() and sibling_bag.open("rb").read(13) == b"#ROSBAG V2.0\n":
            return sibling_bag
        existing_bag = out_dir / archive_or_bag.name.replace(".tar.gz", "")
        if existing_bag.exists() and existing_bag.open("rb").read(13) == b"#ROSBAG V2.0\n":
            return existing_bag
        bag_dir = out_dir / "bag"
        bag_dir.mkdir(parents=True, exist_ok=True)
        bag_path = bag_dir / archive_or_bag.name.replace(".tar.gz", "")
        if bag_path.exists() and bag_path.open("rb").read(13) == b"#ROSBAG V2.0\n":
            return bag_path
        # The archive is a gzip-compressed tar with one PAX header and one bag member.
        with gzip.open(archive_or_bag, "rb") as gz:
            while True:
                header = gz.read(512)
                if not header or header == b"\0" * 512:
                    break
                name = header[0:100].rstrip(b"\0").decode("utf-8", errors="replace")
                size = int(header[124:136].rstrip(b"\0 ") or b"0", 8)
                blocks = ((size + 511) // 512) * 512
                if name.endswith(".bag") and not name.startswith("PaxHeader/"):
                    with bag_path.open("wb") as f:
                        remaining = size
                        while remaining > 0:
                            chunk = gz.read(min(8 * 1024 * 1024, remaining))
                            if not chunk:
                                raise RuntimeError("Unexpected EOF while extracting bag")
                            f.write(chunk)
                            remaining -= len(chunk)
                        padding = blocks - size
                        if padding:
                            gz.read(padding)
                    return bag_path
                gz.read(blocks)
        raise RuntimeError(f"No .bag member found in {archive_or_bag}")
    raise RuntimeError(f"Unsupported input: {archive_or_bag}")


def _write_imu(reader: AnyReader, out_path: Path, topic: str = "/imu/data") -> tuple[int, float, float, float]:
    conns = [c for c in reader.connections if c.topic == topic]
    if not conns:
        raise RuntimeError(f"Topic missing: {topic}")
    conn = conns[0]
    rows = []
    for c, _, raw in reader.messages(connections=[conn]):
        msg = reader.deserialize(raw, c.msgtype)
        unix = _stamp_to_unix(msg.header.stamp)
        week, tow = _unix_to_gps_week_tow(unix)
        rows.append(
            {
                "week": week,
                "tow": tow,
                "gyro": np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z], dtype=float),
                "acc": np.array(
                    [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z], dtype=float
                ),
            }
        )
    rows.sort(key=lambda r: r["tow"])
    if len(rows) < 2:
        raise RuntimeError(f"Not enough IMU messages on {topic}")
    dts = np.diff([r["tow"] for r in rows])
    valid_dt = dts[(dts > 0.0) & np.isfinite(dts)]
    nominal_dt = float(np.median(valid_dt))
    rate = float(round(1.0 / nominal_dt))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for i, row in enumerate(rows):
            dt = nominal_dt if i == 0 else row["tow"] - rows[i - 1]["tow"]
            if not np.isfinite(dt) or dt <= 0.0 or dt > 1.0:
                dt = nominal_dt
            dtheta = row["gyro"] * dt
            # The ROS bag IMU linear_acceleration z sign is opposite to the
            # specific-force convention used by the NED INS mechanization.
            # Keep this dataset-specific conversion here so other datasets and
            # the shared IMU loader/mechanization remain untouched.
            acc = row["acc"].copy()
            acc[2] *= -1.0
            dvel = acc * dt
            f.write(
                f"{row['tow']:.9f} "
                f"{dtheta[0]:.12e} {dtheta[1]:.12e} {dtheta[2]:.12e} "
                f"{dvel[0]:.12e} {dvel[1]:.12e} {dvel[2]:.12e}\n"
            )
    return len(rows), rate, rows[0]["tow"], rows[-1]["tow"]


def _write_reference_from_inspvax(reader: AnyReader, out_path: Path, topic: str = "/novatel_data/inspvax") -> dict:
    conns = [c for c in reader.connections if c.topic == topic]
    if not conns:
        raise RuntimeError(f"Topic missing: {topic}")
    conn = conns[0]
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
    rows = []
    for c, _, raw in reader.messages(connections=[conn]):
        msg = reader.deserialize(raw, c.msgtype)
        week, tow = _common_header_week_tow(msg.header)
        rows.append(
            {
                "ROS Time (s)": f"{tow:.9f}",
                "GPS Week": week,
                "GPS TOW (s)": f"{tow:.9f}",
                "Latitude (deg)": f"{float(msg.latitude):.12f}",
                "Longitude (deg)": f"{float(msg.longitude):.12f}",
                "Altitude (m)": f"{float(msg.altitude):.6f}",
                "East Velocity (m/s)": f"{float(msg.east_velocity):.9f}",
                "North Velocity (m/s)": f"{float(msg.north_velocity):.9f}",
                "Up Velocity (m/s)": f"{float(msg.up_velocity):.9f}",
                "Roll (deg)": f"{float(msg.roll):.9f}",
                "Pitch (deg)": f"{float(msg.pitch):.9f}",
                "Heading (deg)": f"{float(msg.azimuth):.9f}",
                "_tow": tow,
            }
        )
    rows.sort(key=lambda r: r["_tow"])
    if not rows:
        raise RuntimeError(f"No reference messages on {topic}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})
    first = rows[0]
    return {
        "count": len(rows),
        "start_tow": float(first["_tow"]),
        "end_tow": float(rows[-1]["_tow"]),
        "initial_blh_deg_m": [
            float(first["Latitude (deg)"]),
            float(first["Longitude (deg)"]),
            float(first["Altitude (m)"]),
        ],
        "initial_velocity_ned": [
            float(first["North Velocity (m/s)"]),
            float(first["East Velocity (m/s)"]),
            -float(first["Up Velocity (m/s)"]),
        ],
        "initial_attitude_rpy_deg": [
            float(first["Roll (deg)"]),
            float(first["Pitch (deg)"]),
            float(first["Heading (deg)"]),
        ],
    }


def _reference_state_at(reference_csv: Path, target_tow: float) -> dict:
    rows = []
    with reference_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        raise RuntimeError(f"No rows in reference CSV: {reference_csv}")
    best = min(rows, key=lambda row: abs(float(row["GPS TOW (s)"]) - float(target_tow)))
    return {
        "tow": float(best["GPS TOW (s)"]),
        "initial_blh_deg_m": [
            float(best["Latitude (deg)"]),
            float(best["Longitude (deg)"]),
            float(best["Altitude (m)"]),
        ],
        "initial_velocity_ned": [
            float(best["North Velocity (m/s)"]),
            float(best["East Velocity (m/s)"]),
            -float(best["Up Velocity (m/s)"]),
        ],
        "initial_attitude_rpy_deg": [
            float(best["Roll (deg)"]),
            float(best["Pitch (deg)"]),
            float(best["Heading (deg)"]),
        ],
    }


def _write_gnss_solution(reader: AnyReader, out_path: Path, topic: str = "/novatel_data/bestpos") -> int:
    conns = [c for c in reader.connections if c.topic == topic]
    if not conns:
        return 0
    conn = conns[0]
    fields = [
        "GPS Week",
        "GPS TOW (s)",
        "Latitude (deg)",
        "Longitude (deg)",
        "Altitude (m)",
        "std_n_m",
        "std_e_m",
        "std_d_m",
        "position_type",
        "solution_status",
        "svs",
        "sol_svs",
    ]
    rows = []
    for c, _, raw in reader.messages(connections=[conn]):
        msg = reader.deserialize(raw, c.msgtype)
        week, tow = _common_header_week_tow(msg.header)
        rows.append(
            {
                "GPS Week": week,
                "GPS TOW (s)": f"{tow:.9f}",
                "Latitude (deg)": f"{float(msg.latitude):.12f}",
                "Longitude (deg)": f"{float(msg.longitude):.12f}",
                "Altitude (m)": f"{float(msg.altitude):.6f}",
                "std_n_m": f"{float(msg.latitude_std):.6f}",
                "std_e_m": f"{float(msg.longitude_std):.6f}",
                "std_d_m": f"{float(msg.altitude_std):.6f}",
                "position_type": int(msg.position_type),
                "solution_status": int(msg.solution_status),
                "svs": int(msg.svs),
                "sol_svs": int(msg.sol_svs),
                "_tow": tow,
            }
        )
    rows.sort(key=lambda r: r["_tow"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})
    return len(rows)


def _write_imu_param(path: Path) -> None:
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


def _write_config(name: str, out_dir: Path, info: dict, imu_rate_hz: float) -> Path:
    cfg = {
        "project": {
            "name": f"TC_GNSS_INS_{name}",
            "description": "ROS bag solved GNSS/INS dataset converted for IMU/reference use.",
        },
        "data": {
            "imu_path": "./data/HK2020/imu.txt",
            "truth_path": "./data/HK2020/reference.csv",
            "gnss_raw_path": "./data/HK2020/gnss_preprocessed/gnss_raw.csv",
            "doppler_path": "./data/HK2020/gnss_preprocessed/doppler_velocity.csv",
            "imu_param_path": "./data/HK2020/xsens_imu_param.yaml",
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
            "weight_model": "not_available_in_bag",
            "use_preprocessed": False,
            "use_doppler": False,
            "init_from_wls": False,
        },
        "filter": {
            "mode": "IMU_REFERENCE_ONLY_UNTIL_RAW_GNSS_AVAILABLE",
            "use_imu_scale_state": False,
            "use_clock_drift_state": False,
        },
    }
    path = PROJECT_DIR / "config" / f"tc_gins_{name}.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return path


def convert(args) -> dict:
    source = Path(args.input).resolve()
    name = args.name
    out_dir = PROJECT_DIR / "data" / "HK2020"
    out_dir.mkdir(parents=True, exist_ok=True)
    bag_path = _open_bag_path(source, PROJECT_DIR / "data" / "rosbags")
    with AnyReader([bag_path]) as reader:
        imu_count, imu_rate_hz, imu_start, imu_end = _write_imu(reader, out_dir / "imu.txt")
        ref_info = _write_reference_from_inspvax(reader, out_dir / "reference.csv")
        gnss_count = _write_gnss_solution(reader, out_dir / "gnss_solution.csv")
    reference_full_start = float(ref_info["start_tow"])
    reference_full_end = float(ref_info["end_tow"])
    overlap_start = max(float(imu_start), float(ref_info["start_tow"]))
    overlap_end = min(float(imu_end), float(ref_info["end_tow"]))
    if overlap_start >= overlap_end:
        raise RuntimeError(
            f"IMU/reference time ranges do not overlap: imu=({imu_start},{imu_end}) "
            f"ref=({ref_info['start_tow']},{ref_info['end_tow']})"
        )
    init_info = _reference_state_at(out_dir / "reference.csv", overlap_start)
    ref_info["start_tow"] = overlap_start
    ref_info["end_tow"] = overlap_end
    ref_info["initial_blh_deg_m"] = init_info["initial_blh_deg_m"]
    ref_info["initial_velocity_ned"] = init_info["initial_velocity_ned"]
    ref_info["initial_attitude_rpy_deg"] = init_info["initial_attitude_rpy_deg"]
    _write_imu_param(out_dir / "xsens_imu_param.yaml")
    cfg_path = _write_config(name, out_dir, ref_info, imu_rate_hz)
    report = {
        "source": str(source),
        "bag_path": str(bag_path),
        "output_dir": str(out_dir),
        "config": str(cfg_path),
        "imu_count": imu_count,
        "imu_rate_hz": int(round(imu_rate_hz)),
        "imu_start_tow": imu_start,
        "imu_end_tow": imu_end,
        "reference_count": ref_info["count"],
        "reference_full_start_tow": reference_full_start,
        "reference_full_end_tow": reference_full_end,
        "process_start_tow": overlap_start,
        "process_end_tow": overlap_end,
        "initial_state_reference_tow": init_info["tow"],
        "gnss_solution_count": gnss_count,
        "tc_gnss_raw_available": False,
        "note": "Bag has solved GNSS/INS topics, not raw per-satellite pseudorange observations.",
    }
    with (out_dir / "conversion_report.txt").open("w", encoding="utf-8") as f:
        for key, value in report.items():
            f.write(f"{key}={value}\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Convert solved ROS bag topics to repo-friendly CSV files.")
    parser.add_argument(
        "--input",
        default=str(PROJECT_DIR / "data" / "2020-03-14-16-45-35.bag.tar.gz"),
        help="Path to .bag or .bag.tar.gz.",
    )
    parser.add_argument("--name", default="rosbag_2020_03_14_16_45_35")
    args = parser.parse_args()
    report = convert(args)
    print("[ROSBAG_SOLVED_DATASET_PREPARED]")
    for key, value in report.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
