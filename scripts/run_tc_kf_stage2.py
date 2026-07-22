#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Stage 2 TC-KF validation: INS propagation plus pseudorange update.

This is the first online chain test.  IMU mechanization propagates the nominal
PVA state, and each GNSS epoch updates only [ECEF position, GPS clock, BDS clock]
with the Stage-1 pseudorange EKF update.  Velocity, attitude, and IMU biases are
left as propagated nominal quantities in this stage.
"""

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
from common.types import IMU  # noqa: E402
from fileio.imufileloader import ImuFileLoader  # noqa: E402
from gnss.measurement import build_preprocessed_tc_measurements  # noqa: E402
from ins.mechanization import INSMech  # noqa: E402
from ins.state import PVA  # noqa: E402
from tc_ekf.pseudorange_epoch import pseudorange_ekf_update  # noqa: E402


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


def _init_pva_from_config(cfg: dict) -> PVA:
    initial = cfg.get("initial_state", {})
    blh_deg = initial["position_blh_deg_m"]
    vel = initial["velocity_ned_mps"]
    rpy_deg = initial["attitude_rpy_deg"]

    pva = PVA()
    pva.pos = np.array([math.radians(blh_deg[0]), math.radians(blh_deg[1]), float(blh_deg[2])], dtype=float)
    pva.vel = np.asarray(vel, dtype=float).reshape(3)
    pva.att.euler = np.radians(np.asarray(rpy_deg, dtype=float).reshape(3))
    pva.att.cbn = RU.euler2matrix(pva.att.euler)
    pva.att.qbn = RU.euler2quaternion(pva.att.euler)
    return pva


def _current_axis_map() -> np.ndarray:
    return np.array(
        [
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=float,
    )


def _estimate_static_imu_bias(imu_path: str, pva0: PVA, duration_s: float):
    data = np.genfromtxt(imu_path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    start_tow = float(data[0, 2])
    seg = data[(data[:, 2] >= start_tow) & (data[:, 2] <= start_tow + duration_s)]
    if seg.shape[0] < 10:
        return np.zeros(3), np.zeros(3), 0

    axis_map = _current_axis_map()
    raw_acc_mean = np.mean(seg[:, 3:6], axis=0)
    raw_gyro_mean = np.mean(seg[:, 6:9], axis=0)
    acc_mean_b = axis_map @ raw_acc_mean
    gyro_mean_b = axis_map @ raw_gyro_mean

    g = Earth.gravity(pva0.pos)
    expected_fb = pva0.att.cbn.T @ np.array([0.0, 0.0, -g], dtype=float)
    expected_wb = pva0.att.cbn.T @ Earth.iewn(pva0.pos[0])
    acc_bias = acc_mean_b - expected_fb
    gyro_bias = gyro_mean_b - expected_wb
    return gyro_bias, acc_bias, int(seg.shape[0])


def _copy_pva(pva: PVA) -> PVA:
    out = PVA()
    out.pos = np.asarray(pva.pos, dtype=float).copy()
    out.vel = np.asarray(pva.vel, dtype=float).copy()
    out.att.euler = np.asarray(pva.att.euler, dtype=float).copy()
    out.att.cbn = np.asarray(pva.att.cbn, dtype=float).copy()
    out.att.qbn = np.asarray(pva.att.qbn, dtype=float).copy()
    return out


def _copy_imu(imu: IMU) -> IMU:
    out = IMU()
    out.time = float(imu.time)
    out.dt = float(imu.dt)
    out.dtheta = np.asarray(imu.dtheta, dtype=float).copy()
    out.dvel = np.asarray(imu.dvel, dtype=float).copy()
    out.odovel = float(getattr(imu, "odovel", 0.0))
    return out


def _state_from_pva(pva: PVA, clock_gps_m: float, clock_bds_m: float) -> np.ndarray:
    ecef = Earth.blh2ecef(pva.pos)
    return np.array([ecef[0], ecef[1], ecef[2], clock_gps_m, clock_bds_m], dtype=float)


def _write_position_back_to_pva(pva: PVA, ecef_xyz: np.ndarray) -> None:
    pva.pos = Earth.ecef2blh(np.asarray(ecef_xyz, dtype=float).reshape(3))


def _local_errors(ref, pva: PVA):
    err = Earth.global2local(ref["blh"], pva.pos)
    return err, float(np.linalg.norm(err[:2])), float(np.linalg.norm(err))


def _rms(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(np.sqrt(np.mean(arr * arr))) if arr.size else np.nan


def _mean(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(np.mean(arr)) if arr.size else np.nan


def _max_abs(values) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(np.max(np.abs(arr))) if arr.size else np.nan


def _write_csv(path: str, rows: list[dict], fieldnames: list[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _inflate_covariance(P: np.ndarray, dt_s: float, pos_rw_m_sqrt_s: float, clock_rw_m_sqrt_s: float) -> np.ndarray:
    dt_s = max(float(dt_s), 0.0)
    Q = np.diag(
        [
            pos_rw_m_sqrt_s**2 * dt_s,
            pos_rw_m_sqrt_s**2 * dt_s,
            pos_rw_m_sqrt_s**2 * dt_s,
            clock_rw_m_sqrt_s**2 * dt_s,
            clock_rw_m_sqrt_s**2 * dt_s,
        ]
    )
    return P + Q


def _apply_imu_bias(imu, gyro_bias_radps: np.ndarray, acc_bias_mps2: np.ndarray):
    imu.dtheta = imu.dtheta - np.asarray(gyro_bias_radps, dtype=float).reshape(3) * imu.dt
    imu.dvel = imu.dvel - np.asarray(acc_bias_mps2, dtype=float).reshape(3) * imu.dt
    return imu


def run_stage2(args):
    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    process_cfg = cfg.get("process", {})
    gnss_cfg = cfg.get("gnss", {})

    imu_path = _resolve_project_path(args.imu or data_cfg["imu_path"])
    gnss_raw_path = _resolve_project_path(args.gnss_raw or data_cfg["gnss_raw_path"])
    doppler_path = _resolve_project_path(args.doppler or data_cfg.get("doppler_path", ""))
    truth_path = _resolve_project_path(args.truth or data_cfg["truth_path"])
    out_dir = _resolve_project_path(args.out_dir or os.path.join(data_cfg.get("output_dir", "./outputs"), "tc_kf_stage2"))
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

    start_tow = float(process_cfg.get("start_time", ref_rows[0]["tow"])) if args.start_tow is None else args.start_tow
    end_cfg = float(process_cfg.get("end_time", -1))
    end_tow = ref_rows[-1]["tow"] if end_cfg < 0 else end_cfg
    if args.end_tow is not None:
        end_tow = args.end_tow

    meas_seq = [m for m in measurements if start_tow <= m.tow <= end_tow]
    if not meas_seq:
        raise RuntimeError("No GNSS measurements in requested time range")

    imu_loader = ImuFileLoader(imu_path, columns=9, rate=int(process_cfg.get("imu_rate_hz", 100)))
    imupre = imu_loader.next()
    imucur = imu_loader.next()
    if imupre is None or imucur is None:
        raise RuntimeError(f"No usable IMU data from {imu_path}")

    pva_ins = _init_pva_from_config(cfg)
    pva_kf = _copy_pva(pva_ins)
    gyro_bias = np.zeros(3, dtype=float)
    acc_bias = np.zeros(3, dtype=float)
    bias_samples = 0
    if args.estimate_static_imu_bias:
        gyro_bias, acc_bias, bias_samples = _estimate_static_imu_bias(imu_path, pva_ins, args.static_bias_duration_s)
    clock_gps = 0.0
    clock_bds = 0.0
    P = np.diag(
        [
            args.initial_position_std_m**2,
            args.initial_position_std_m**2,
            args.initial_position_std_m**2,
            args.initial_clock_std_m**2,
            args.initial_clock_std_m**2,
        ]
    )
    last_update_tow = start_tow

    rows = []
    failed_update = 0
    propagated_imu = 0

    for meas in meas_seq:
        while imucur is not None and imucur.time <= meas.tow + args.imu_time_tolerance:
            if imucur.time >= start_tow - args.imu_time_tolerance:
                imupre_corr = _apply_imu_bias(_copy_imu(imupre), gyro_bias, acc_bias)
                imucur_corr = _apply_imu_bias(_copy_imu(imucur), gyro_bias, acc_bias)
                pva_ins = INSMech.insMech(pva_ins, imupre_corr, imucur_corr)
                pva_kf = INSMech.insMech(pva_kf, imupre_corr, imucur_corr)
                propagated_imu += 1
            imupre = imucur
            imucur = imu_loader.next()

        ref, ref_dt = _nearest_reference(ref_rows, meas.tow, args.max_ref_dt)
        if ref is None:
            continue

        P = _inflate_covariance(P, meas.tow - last_update_tow, args.position_rw_m_sqrt_s, args.clock_rw_m_sqrt_s)
        state_prior = _state_from_pva(pva_kf, clock_gps, clock_bds)
        upd = pseudorange_ekf_update(state_prior, P, meas)
        if upd is None:
            failed_update += 1
            continue

        state_post = upd["state"]
        P = upd["covariance"]
        _write_position_back_to_pva(pva_kf, state_post[:3])
        clock_gps = float(state_post[3])
        clock_bds = float(state_post[4])
        last_update_tow = meas.tow

        err_ins, err_ins_h, err_ins_3d = _local_errors(ref, pva_ins)
        err_kf, err_kf_h, err_kf_3d = _local_errors(ref, pva_kf)
        rows.append(
            {
                "tow": f"{meas.tow:.3f}",
                "ref_dt_s": f"{ref_dt:.6f}",
                "num_obs": int(upd["num_obs"]),
                "ins_err_n_m": f"{err_ins[0]:.6f}",
                "ins_err_e_m": f"{err_ins[1]:.6f}",
                "ins_err_d_m": f"{err_ins[2]:.6f}",
                "ins_err_h_m": f"{err_ins_h:.6f}",
                "ins_err_3d_m": f"{err_ins_3d:.6f}",
                "kf_err_n_m": f"{err_kf[0]:.6f}",
                "kf_err_e_m": f"{err_kf[1]:.6f}",
                "kf_err_d_m": f"{err_kf[2]:.6f}",
                "kf_err_h_m": f"{err_kf_h:.6f}",
                "kf_err_3d_m": f"{err_kf_3d:.6f}",
                "kf_lat_deg": f"{math.degrees(pva_kf.pos[0]):.12f}",
                "kf_lon_deg": f"{math.degrees(pva_kf.pos[1]):.12f}",
                "kf_height_m": f"{pva_kf.pos[2]:.6f}",
                "kf_vel_n_mps": f"{pva_kf.vel[0]:.6f}",
                "kf_vel_e_mps": f"{pva_kf.vel[1]:.6f}",
                "kf_vel_d_mps": f"{pva_kf.vel[2]:.6f}",
                "kf_roll_deg": f"{math.degrees(pva_kf.att.euler[0]):.6f}",
                "kf_pitch_deg": f"{math.degrees(pva_kf.att.euler[1]):.6f}",
                "kf_yaw_deg": f"{math.degrees(pva_kf.att.euler[2]):.6f}",
                "clock_gps_m": f"{clock_gps:.6f}",
                "clock_bds_m": f"{clock_bds:.6f}",
                "dx_pos_norm_m": f"{np.linalg.norm(upd['dx'][:3]):.6f}",
                "prefit_rms_m": f"{upd['prefit_rms_m']:.6f}",
                "postfit_rms_m": f"{upd['postfit_rms_m']:.6f}",
                "normal_cond": f"{upd['normal_cond']:.6e}",
            }
        )

    if not rows:
        raise RuntimeError("Stage 2 produced no updated epochs")

    nav_path = os.path.join(out_dir, "nav_tc_kf_stage2.csv")
    metrics_path = os.path.join(out_dir, "tc_kf_stage2_metrics.csv")
    summary_path = os.path.join(out_dir, "tc_kf_stage2_summary.txt")
    fields = list(rows[0].keys())
    _write_csv(nav_path, rows, fields)

    numeric = {
        key: np.asarray([float(row[key]) for row in rows], dtype=float)
        for key in fields
        if key not in ("tow",)
    }
    metric_rows = [
        {"metric": "epochs_loaded", "value": len(meas_seq), "unit": "epoch"},
        {"metric": "epochs_updated", "value": len(rows), "unit": "epoch"},
        {"metric": "imu_steps_propagated", "value": propagated_imu, "unit": "step"},
        {"metric": "epochs_failed_update", "value": failed_update, "unit": "epoch"},
        {"metric": "ins_err_h_rmse", "value": _rms(numeric["ins_err_h_m"]), "unit": "m"},
        {"metric": "ins_err_3d_rmse", "value": _rms(numeric["ins_err_3d_m"]), "unit": "m"},
        {"metric": "kf_err_h_rmse", "value": _rms(numeric["kf_err_h_m"]), "unit": "m"},
        {"metric": "kf_err_3d_rmse", "value": _rms(numeric["kf_err_3d_m"]), "unit": "m"},
        {"metric": "kf_err_h_mean", "value": _mean(numeric["kf_err_h_m"]), "unit": "m"},
        {"metric": "kf_err_3d_mean", "value": _mean(numeric["kf_err_3d_m"]), "unit": "m"},
        {"metric": "kf_err_3d_max", "value": _max_abs(numeric["kf_err_3d_m"]), "unit": "m"},
        {"metric": "prefit_rms_mean", "value": _mean(numeric["prefit_rms_m"]), "unit": "m"},
        {"metric": "postfit_rms_mean", "value": _mean(numeric["postfit_rms_m"]), "unit": "m"},
    ]
    _write_csv(metrics_path, metric_rows, ["metric", "value", "unit"])

    lines = [
        "[TC_KF_STAGE2]",
        f"imu_path={imu_path}",
        f"gnss_raw_path={gnss_raw_path}",
        f"truth_path={truth_path}",
        "chain=INS propagation + pseudorange EKF position/clock update",
        "state_update=[x_ecef,y_ecef,z_ecef,b_G,b_C]",
        "residual=meas-(rho+sagnac+b_sys)",
        "R_i=pseudorangeSigma(obs)^2; shared with TC-MHE",
        f"start_tow={start_tow:.3f}",
        f"end_tow={end_tow:.3f}",
        f"epochs_loaded={len(meas_seq)}",
        f"epochs_updated={len(rows)}",
        f"imu_steps_propagated={propagated_imu}",
        f"epochs_failed_update={failed_update}",
        f"estimate_static_imu_bias={args.estimate_static_imu_bias}",
        f"static_bias_samples={bias_samples}",
        f"gyro_bias_radps={gyro_bias.tolist()}",
        f"gyro_bias_dph={(np.degrees(gyro_bias) * 3600.0).tolist()}",
        f"acc_bias_mps2={acc_bias.tolist()}",
        "",
        "[METRICS]",
    ]
    for row in metric_rows[4:]:
        lines.append(f"{row['metric']}={float(row['value']):.9f} {row['unit']}")
    lines.extend(["", "[OUTPUTS]", f"nav={nav_path}", f"metrics={metrics_path}"])
    os.makedirs(out_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return summary_path, lines


def main():
    parser = argparse.ArgumentParser(description="Run Stage 2 TC-KF: INS propagation + pseudorange update.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--imu", default=None)
    parser.add_argument("--gnss-raw", default=None)
    parser.add_argument("--doppler", default=None)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--initial-position-std-m", type=float, default=30.0)
    parser.add_argument("--initial-clock-std-m", type=float, default=1.0e6)
    parser.add_argument("--position-rw-m-sqrt-s", type=float, default=10.0)
    parser.add_argument("--clock-rw-m-sqrt-s", type=float, default=1000.0)
    parser.add_argument("--imu-time-tolerance", type=float, default=0.002)
    parser.add_argument("--estimate-static-imu-bias", action="store_true")
    parser.add_argument("--static-bias-duration-s", type=float, default=30.0)
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--end-tow", type=float, default=None)
    args = parser.parse_args()

    summary_path, lines = run_stage2(args)
    print(f"[TC_KF_STAGE2] summary={summary_path}")
    for line in lines:
        if line.startswith("epochs_") or line.startswith("imu_steps") or line.startswith("ins_") or line.startswith("kf_") or line.startswith("prefit") or line.startswith("postfit"):
            print(line)


if __name__ == "__main__":
    main()
