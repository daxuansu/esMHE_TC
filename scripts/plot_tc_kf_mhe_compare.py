#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Plot TC-EKF/TC-MHE comparison figures.

The script reads estimator CSV outputs and the reference trajectory, aligns
all series by nearest reference TOW, then saves figures for position, velocity,
attitude errors, and the horizontal trajectory.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from bisect import bisect_left
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common.earth import Earth  # noqa: E402


COLORS = {
    "truth": "#2A9D8F",
    "ekf": "#E76F51",
    "mhe": "#457B9D",
    "grid": "#D7DEE8",
    "axis": "#596275",
}


def _setup_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.labelsize": 12,
            "axes.titlesize": 13,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "axes.linewidth": 1.0,
            "figure.dpi": 120,
            "savefig.dpi": 300,
        }
    )


def _style_axis(ax) -> None:
    ax.grid(True, color=COLORS["grid"], linewidth=0.8, alpha=0.85)
    for spine in ax.spines.values():
        spine.set_color(COLORS["axis"])
        spine.set_linewidth(0.9)


def _save_figure(fig, out_path: str) -> None:
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = str(Path(out_path).with_suffix(".pdf"))
    fig.savefig(pdf_path, bbox_inches="tight")


def _resolve_project_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(PROJECT_DIR, path))


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_csv(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append({str(k).strip(): v for k, v in row.items()})
    return rows


def _float(row: dict, key: str, default=np.nan) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _load_reference(path: str) -> list[dict]:
    rows = []
    for row in _load_csv(path):
        try:
            blh = np.array(
                [
                    math.radians(float(row["Latitude (deg)"])),
                    math.radians(float(row["Longitude (deg)"])),
                    float(row["Altitude (m)"]),
                ],
                dtype=float,
            )
            rows.append(
                {
                    "tow": float(row["GPS TOW (s)"]),
                    "blh": blh,
                    "vel_ned": np.array(
                        [
                            float(row["North Velocity (m/s)"]),
                            float(row["East Velocity (m/s)"]),
                            -float(row["Up Velocity (m/s)"]),
                        ],
                        dtype=float,
                    ),
                    "rpy_deg": np.array(
                        [float(row["Roll (deg)"]), float(row["Pitch (deg)"]), float(row["Heading (deg)"])],
                        dtype=float,
                    ),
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
        return None
    best = min(candidates, key=lambda i: abs(ref_rows[i]["tow"] - tow))
    if abs(ref_rows[best]["tow"] - tow) > max_dt:
        return None
    return ref_rows[best]


def _wrap_angle_deg(angle: np.ndarray) -> np.ndarray:
    return (angle + 180.0) % 360.0 - 180.0


def _estimator_series(rows: list[dict], kind: str, ref_rows: list[dict], max_ref_dt: float) -> dict:
    out = {
        "tow": [],
        "t": [],
        "err_n": [],
        "err_e": [],
        "err_d": [],
        "err_h": [],
        "err_3d": [],
        "vel_n": [],
        "vel_e": [],
        "vel_d": [],
        "vel_h": [],
        "vel_3d": [],
        "att_r": [],
        "att_p": [],
        "att_y": [],
        "lat": [],
        "lon": [],
        "hgt": [],
    }
    for row in rows:
        tow = _float(row, "tow")
        ref = _nearest_reference(ref_rows, tow, max_ref_dt)
        if ref is None:
            continue
        if kind == "kf":
            pos = np.array(
                [
                    math.radians(_float(row, "kf_lat_deg")),
                    math.radians(_float(row, "kf_lon_deg")),
                    _float(row, "kf_height_m"),
                ],
                dtype=float,
            )
            vel = np.array([_float(row, "kf_vel_n_mps"), _float(row, "kf_vel_e_mps"), _float(row, "kf_vel_d_mps")])
            rpy = np.array([_float(row, "kf_roll_deg"), _float(row, "kf_pitch_deg"), _float(row, "kf_yaw_deg")])
        else:
            pos = np.array(
                [
                    math.radians(_float(row, "lat_deg")),
                    math.radians(_float(row, "lon_deg")),
                    _float(row, "height_m"),
                ],
                dtype=float,
            )
            vel = np.array([_float(row, "vel_n_mps"), _float(row, "vel_e_mps"), _float(row, "vel_d_mps")])
            rpy = np.array([_float(row, "roll_deg"), _float(row, "pitch_deg"), _float(row, "yaw_deg")])

        err = Earth.global2local(ref["blh"], pos)
        vel_err = vel - ref["vel_ned"]
        att_err = _wrap_angle_deg(rpy - ref["rpy_deg"]) if np.all(np.isfinite(rpy)) else np.full(3, np.nan)
        out["tow"].append(tow)
        out["err_n"].append(err[0])
        out["err_e"].append(err[1])
        out["err_d"].append(err[2])
        out["err_h"].append(float(np.linalg.norm(err[:2])))
        out["err_3d"].append(float(np.linalg.norm(err)))
        out["vel_n"].append(vel_err[0])
        out["vel_e"].append(vel_err[1])
        out["vel_d"].append(vel_err[2])
        out["vel_h"].append(float(np.linalg.norm(vel_err[:2])))
        out["vel_3d"].append(float(np.linalg.norm(vel_err)))
        out["att_r"].append(att_err[0])
        out["att_p"].append(att_err[1])
        out["att_y"].append(att_err[2])
        out["lat"].append(math.degrees(pos[0]))
        out["lon"].append(math.degrees(pos[1]))
        out["hgt"].append(pos[2])
    for key in list(out):
        out[key] = np.asarray(out[key], dtype=float)
    if out["tow"].size:
        out["t"] = out["tow"] - out["tow"][0]
    return out


def _reference_series(ref_rows: list[dict], tow_min: float, tow_max: float) -> dict:
    sel = [r for r in ref_rows if tow_min <= r["tow"] <= tow_max]
    if not sel:
        return {"tow": np.empty(0), "east": np.empty(0), "north": np.empty(0), "hgt": np.empty(0), "ref0": None}
    ref0 = sel[0]["blh"]
    local = np.asarray([Earth.global2local(ref0, r["blh"]) for r in sel], dtype=float)
    return {
        "tow": np.asarray([r["tow"] for r in sel], dtype=float),
        "north": local[:, 0],
        "east": local[:, 1],
        "hgt": np.asarray([r["blh"][2] for r in sel], dtype=float),
        "ref0": ref0,
    }


def _est_local_xy(series: dict, ref0: np.ndarray):
    local = []
    for lat, lon, hgt in zip(series["lat"], series["lon"], series["hgt"]):
        local.append(Earth.global2local(ref0, np.array([math.radians(lat), math.radians(lon), hgt], dtype=float)))
    local = np.asarray(local, dtype=float)
    return local[:, 1], local[:, 0]


def _rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x * x))) if x.size else float("nan")


def _plot_position(kf: dict, mhe: dict, out_path: str):
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    specs = [
        ("err_n", "North error (m)"),
        ("err_e", "East error (m)"),
        ("err_d", "Down error (m)"),
        ("err_h", "Horizontal error (m)"),
    ]
    for ax, (key, ylabel) in zip(axes, specs):
        ax.plot(kf["t"], kf[key], label="EKF", color=COLORS["ekf"], linewidth=1.6)
        ax.plot(mhe["t"], mhe[key], label="MHE", color=COLORS["mhe"], linewidth=1.6)
        ax.set_ylabel(ylabel)
        _style_axis(ax)
    axes[0].legend(frameon=True, framealpha=0.95)
    axes[-1].set_xlabel("Time since first estimator epoch (s)")
    fig.suptitle("Position Error Comparison")
    fig.tight_layout()
    _save_figure(fig, out_path)
    plt.close(fig)


def _plot_velocity(kf: dict, mhe: dict, out_path: str):
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    specs = [
        ("vel_n", "North velocity error (m/s)"),
        ("vel_e", "East velocity error (m/s)"),
        ("vel_d", "Down velocity error (m/s)"),
        ("vel_3d", "3D velocity error (m/s)"),
    ]
    for ax, (key, ylabel) in zip(axes, specs):
        ax.plot(kf["t"], kf[key], label="EKF", color=COLORS["ekf"], linewidth=1.6)
        ax.plot(mhe["t"], mhe[key], label="MHE", color=COLORS["mhe"], linewidth=1.6)
        ax.set_ylabel(ylabel)
        _style_axis(ax)
    axes[0].legend(frameon=True, framealpha=0.95)
    axes[-1].set_xlabel("Time since first estimator epoch (s)")
    fig.suptitle("Velocity Error Comparison")
    fig.tight_layout()
    _save_figure(fig, out_path)
    plt.close(fig)


def _plot_attitude(kf: dict, mhe: dict, out_path: str):
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    specs = [
        ("att_r", "Roll error (deg)"),
        ("att_p", "Pitch error (deg)"),
        ("att_y", "Yaw/Heading error (deg)"),
    ]
    for ax, (key, ylabel) in zip(axes, specs):
        if np.any(np.isfinite(kf[key])):
            ax.plot(kf["t"], kf[key], label="EKF", color=COLORS["ekf"], linewidth=1.6)
        if np.any(np.isfinite(mhe[key])):
            ax.plot(mhe["t"], mhe[key], label="MHE", color=COLORS["mhe"], linewidth=1.6)
        if not np.any(np.isfinite(kf[key])) and not np.any(np.isfinite(mhe[key])):
            ax.text(0.5, 0.5, "attitude output unavailable", transform=ax.transAxes, ha="center")
        ax.set_ylabel(ylabel)
        _style_axis(ax)
    axes[0].legend(frameon=True, framealpha=0.95)
    axes[-1].set_xlabel("Time since first estimator epoch (s)")
    fig.suptitle("Attitude Error Comparison")
    fig.tight_layout()
    _save_figure(fig, out_path)
    plt.close(fig)


def _plot_trajectory(kf: dict, mhe: dict, ref: dict, out_path: str):
    if ref.get("ref0") is None:
        raise RuntimeError("No reference trajectory samples overlap with estimator outputs.")
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 6.6))
    ax.plot(ref["east"], ref["north"], color=COLORS["truth"], linewidth=3.0, label="Truth", zorder=3)
    kf_e, kf_n = _est_local_xy(kf, ref["ref0"])
    mhe_e, mhe_n = _est_local_xy(mhe, ref["ref0"])
    ax.plot(kf_e, kf_n, color=COLORS["ekf"], linewidth=2.2, alpha=0.94, label="EKF", zorder=2)
    ax.plot(mhe_e, mhe_n, color=COLORS["mhe"], linewidth=2.2, alpha=0.94, label="MHE", zorder=2)
    if ref["east"].size:
        ax.scatter(ref["east"][0], ref["north"][0], s=42, color=COLORS["truth"], marker="o", edgecolor="white", linewidth=0.8, zorder=4)
        ax.scatter(ref["east"][-1], ref["north"][-1], s=58, color=COLORS["truth"], marker="s", edgecolor="white", linewidth=0.8, zorder=4)
    ax.set_xlabel("East displacement (m)")
    ax.set_ylabel("North displacement (m)")
    ax.set_title("Horizontal Trajectory")
    ax.axis("equal")
    _style_axis(ax)
    ax.legend(loc="best", frameon=True, framealpha=0.96)
    fig.tight_layout()
    _save_figure(fig, out_path)
    plt.close(fig)


def _write_summary(path: str, kf: dict, mhe: dict):
    rows = []
    for label, data in (("EKF", kf), ("MHE", mhe)):
        for key, unit in (
            ("err_h", "m"),
            ("err_3d", "m"),
            ("vel_3d", "m/s"),
            ("att_r", "deg"),
            ("att_p", "deg"),
            ("att_y", "deg"),
        ):
            vals = data[key]
            vals = vals[np.isfinite(vals)]
            rows.append(
                {
                    "method": label,
                    "metric": key,
                    "count": int(vals.size),
                    "mean": float(np.mean(np.abs(vals))) if vals.size else np.nan,
                    "rms": _rms(vals),
                    "max_abs": float(np.max(np.abs(vals))) if vals.size else np.nan,
                    "unit": unit,
                }
            )
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "metric", "count", "mean", "rms", "max_abs", "unit"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    _setup_matplotlib()
    parser = argparse.ArgumentParser(description="Plot TC-EKF/TC-MHE position, velocity, attitude, and trajectory.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument(
        "--kf-nav",
        default=os.path.join(PROJECT_DIR, "outputs", "tc_kf_qc_postfit20_shared_weight", "nav_tc_kf_stage3.csv"),
    )
    parser.add_argument(
        "--mhe-nav",
        default=os.path.join(
            PROJECT_DIR, "outputs", "tc_mhe_qc_postfit20_softl1_shared_weight", "tc_mhe_closed_loop_nav.csv"
        ),
    )
    parser.add_argument("--truth", default=None)
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_DIR, "outputs", "tc_kf_mhe_compare_plots"))
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    args = parser.parse_args()

    cfg = _load_config(args.config)
    truth_path = _resolve_project_path(args.truth or cfg["data"]["truth_path"])
    kf_rows = _load_csv(_resolve_project_path(args.kf_nav))
    mhe_rows = _load_csv(_resolve_project_path(args.mhe_nav))
    ref_rows = _load_reference(truth_path)
    if not kf_rows or not mhe_rows or not ref_rows:
        raise RuntimeError("Missing EKF, MHE, or reference data for plotting.")

    out_dir = Path(_resolve_project_path(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    kf = _estimator_series(kf_rows, "kf", ref_rows, args.max_ref_dt)
    mhe = _estimator_series(mhe_rows, "mhe", ref_rows, args.max_ref_dt)
    if kf["tow"].size == 0 or mhe["tow"].size == 0:
        raise RuntimeError(
            f"No aligned samples for plotting: EKF={kf['tow'].size}, MHE={mhe['tow'].size}. "
            "Check reference path and --max-ref-dt."
        )
    tow_min = min(np.nanmin(kf["tow"]), np.nanmin(mhe["tow"]))
    tow_max = max(np.nanmax(kf["tow"]), np.nanmax(mhe["tow"]))
    kf["t"] = kf["tow"] - tow_min
    mhe["t"] = mhe["tow"] - tow_min
    ref = _reference_series(ref_rows, tow_min, tow_max)

    _plot_position(kf, mhe, str(out_dir / "position_error_compare.png"))
    _plot_velocity(kf, mhe, str(out_dir / "velocity_error_compare.png"))
    _plot_attitude(kf, mhe, str(out_dir / "attitude_error_compare.png"))
    _plot_trajectory(kf, mhe, ref, str(out_dir / "horizontal_trajectory_compare.png"))
    _write_summary(str(out_dir / "plot_metrics_summary.csv"), kf, mhe)

    print(f"[PLOT_TC_COMPARE] out_dir={out_dir}")
    print(f"position={out_dir / 'position_error_compare.png'}")
    print(f"velocity={out_dir / 'velocity_error_compare.png'}")
    print(f"attitude={out_dir / 'attitude_error_compare.png'}")
    print(f"trajectory={out_dir / 'horizontal_trajectory_compare.png'}")
    print(f"summary={out_dir / 'plot_metrics_summary.csv'}")


if __name__ == "__main__":
    main()
