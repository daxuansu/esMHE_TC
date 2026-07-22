#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Stage 3 TC-KF validation: full INS error-state propagation.

The nominal PVA state is propagated by the INS mechanization. In parallel, a
17-state error covariance is propagated at each IMU step:

    dx = [dp_n, dv_n, dtheta, dbg, dba, db_G, db_C, dbdot_G, dbdot_C]

At each GNSS epoch, pseudorange residuals update the full error state; the
estimated correction is fed back into position, velocity, attitude, IMU biases,
GPS/BDS receiver clocks, and GPS/BDS receiver clock drifts.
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
from scipy.optimize import least_squares


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common.earth import Earth  # noqa: E402
from common.rotation import RotationUtils as RU  # noqa: E402
from common.types import IMU  # noqa: E402
from fileio.imufileloader import ImuFileLoader  # noqa: E402
from gnss.measurement import build_preprocessed_tc_measurements  # noqa: E402
from gnss.qc import apply_gnss_quality_control  # noqa: E402
from gnss.wls import solve_dual_clock_preprocessed_fixed_position, solve_dual_clock_preprocessed_wls  # noqa: E402
from ins.mechanization import INSMech  # noqa: E402
from ins.state import PVA  # noqa: E402
from tc_ekf.error_state import (  # noqa: E402
    doppler_velocity_error_state_update,
    feedback_error_state,
    initial_error_covariance,
    parse_xsens_imu_noise,
    propagate_error_covariance,
    pseudorange_error_state_update,
)


class _ProgressPrinter:
    def __init__(self, tag: str, total: int, enabled: bool = True):
        self.tag = str(tag)
        self.total = max(int(total), 1)
        self.enabled = bool(enabled)
        self.last_pct = -1

    def update(self, done: int) -> None:
        if not self.enabled:
            return
        pct = int(np.floor(max(0, min(int(done), self.total)) * 100.0 / self.total))
        if pct != self.last_pct:
            print(f"\r[{self.tag}] progress={pct:3d}%", end="", flush=True)
            self.last_pct = pct

    def finish(self) -> None:
        if self.enabled:
            self.update(self.total)
            print()


def _line_value(lines: list[str], key: str, default: str = "nan") -> str:
    prefix = f"{key}="
    for line in lines:
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return default


def _print_run_summary(tag: str, method: str, summary_path: str, lines: list[str]) -> None:
    aliases = {
        "gnss_epochs_requested": ("epochs_loaded", "gnss_epochs_requested"),
        "result_epochs": ("epochs_updated", "solved_windows"),
        "failed_count": ("epochs_failed_update", "failed_windows"),
        "err_h_rmse": ("kf_err_h_rmse", "mhe_err_h_rmse"),
        "err_3d_rmse": ("kf_err_3d_rmse", "mhe_err_3d_rmse"),
        "vel_err_3d_rmse": ("kf_vel_err_3d_rmse", "mhe_vel_err_3d_rmse"),
    }
    print(f"[{tag}] summary={summary_path}")
    print(f"method={method}")
    for out_key, candidates in aliases.items():
        value = "nan"
        for candidate in candidates:
            value = _line_value(lines, candidate, default="nan")
            if value != "nan":
                break
        if out_key.endswith("_rmse"):
            value = value.split()[0]
        print(f"{out_key}={value}")
    print(f"imu_steps_propagated={_line_value(lines, 'imu_steps_propagated')}")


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
                vel_ned = np.array(
                    [
                        float(row["North Velocity (m/s)"]),
                        float(row["East Velocity (m/s)"]),
                        -float(row["Up Velocity (m/s)"]),
                    ],
                    dtype=float,
                )
                out = {"tow": tow, "blh": blh, "ecef": Earth.blh2ecef(blh), "vel_ned": vel_ned}
                if "Roll (deg)" in row and "Pitch (deg)" in row and "Heading (deg)" in row:
                    rpy_deg = np.array(
                        [
                            float(row["Roll (deg)"]),
                            float(row["Pitch (deg)"]),
                            float(row["Heading (deg)"]),
                        ],
                        dtype=float,
                    )
                    if np.all(np.isfinite(rpy_deg)):
                        out["rpy_deg"] = rpy_deg
                rows.append(out)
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


def _set_attitude_from_euler(pva: PVA, euler_rad: np.ndarray) -> None:
    pva.att.euler = np.asarray(euler_rad, dtype=float).reshape(3)
    pva.att.cbn = RU.euler2matrix(pva.att.euler)
    pva.att.qbn = RU.euler2quaternion(pva.att.euler)


def _nearest_reference_attitude_from_config(cfg: dict, tow: float, max_dt: float):
    truth_path = str(cfg.get("data", {}).get("truth_path", "") or "").strip()
    if not truth_path:
        return None
    try:
        ref_rows = _load_reference(_resolve_project_path(truth_path))
        ref, dt = _nearest_reference(ref_rows, tow, max_dt)
    except (OSError, KeyError, TypeError, ValueError):
        return None
    if ref is None or "rpy_deg" not in ref:
        return None
    rpy_deg = np.asarray(ref["rpy_deg"], dtype=float).reshape(3)
    if not np.all(np.isfinite(rpy_deg)):
        return None
    return {
        "euler_rad": np.radians(rpy_deg),
        "rpy_deg": rpy_deg,
        "dt": float(dt),
        "path": _resolve_project_path(truth_path),
    }


def _valid_doppler_for_initialization(meas, max_res_norm: float = 10.0, min_sats: int = 4) -> bool:
    vel_e = getattr(meas, "doppler_velocity_ecef", None)
    used = int(getattr(meas, "doppler_used_sats", 0) or 0)
    res_norm = float(getattr(meas, "doppler_res_norm", np.nan))
    return (
        vel_e is not None
        and np.all(np.isfinite(np.asarray(vel_e, dtype=float)))
        and used >= min_sats
        and (not np.isfinite(res_norm) or res_norm <= max_res_norm)
    )


def _estimate_initial_velocity_from_doppler(
    meas_seq,
    pos_blh: np.ndarray,
    start_tow: float,
    max_res_norm: float,
):
    for meas in meas_seq:
        if meas.tow < start_tow:
            continue
        if not _valid_doppler_for_initialization(meas, max_res_norm=max_res_norm):
            continue
        vel_e = np.asarray(meas.doppler_velocity_ecef, dtype=float).reshape(3)
        vel_ned = Earth.cne(pos_blh).T @ vel_e
        cov_ned = None
        cov_e = getattr(meas, "doppler_cov", None)
        if cov_e is not None and np.all(np.isfinite(cov_e)):
            cov_ned = Earth.cne(pos_blh).T @ np.asarray(cov_e, dtype=float).reshape(3, 3) @ Earth.cne(pos_blh)
        return {
            "velocity_ned": vel_ned,
            "cov_ned": cov_ned,
            "samples": 1,
            "tow": float(meas.tow),
            "speed_h": float(np.linalg.norm(vel_ned[:2])),
        }
    return None


def _mean_initial_specific_force(imu_path: str, rate_hz: int, start_tow: float, duration_s: float):
    loader = ImuFileLoader(imu_path, columns=9, rate=rate_hz)
    samples = []
    while True:
        imu = loader.next()
        if imu is None:
            break
        if imu.time < start_tow:
            continue
        if imu.time > start_tow + duration_s:
            break
        if imu.dt <= 0.0:
            continue
        fb = np.asarray(imu.dvel, dtype=float).reshape(3) / float(imu.dt)
        if np.all(np.isfinite(fb)):
            samples.append(fb)
    if len(samples) < 10:
        return None
    return np.mean(np.asarray(samples, dtype=float), axis=0), len(samples)


def _estimate_roll_pitch_from_specific_force(pos_blh: np.ndarray, fb_mean_b: np.ndarray, yaw_rad: float):
    """Estimate roll/pitch from gravity direction while keeping yaw fixed."""
    fb = np.asarray(fb_mean_b, dtype=float).reshape(3)
    g = Earth.gravity(pos_blh)

    def residual(rp):
        euler = np.array([rp[0], rp[1], yaw_rad], dtype=float)
        return RU.euler2matrix(euler).T @ np.array([0.0, 0.0, -g], dtype=float) - fb

    sol = least_squares(residual, x0=np.zeros(2), max_nfev=50, xtol=1.0e-12, ftol=1.0e-12, gtol=1.0e-12)
    return np.array([sol.x[0], sol.x[1]], dtype=float), float(np.linalg.norm(residual(sol.x)))


def _set_initial_std_override(cfg: dict, velocity_std=None, attitude_std_deg=None) -> dict:
    out = dict(cfg)
    std = dict(out.get("initial_std", {}))
    if velocity_std is not None:
        std["velocity_ned_mps"] = [float(x) for x in np.asarray(velocity_std, dtype=float).reshape(3)]
    if attitude_std_deg is not None:
        std["attitude_rpy_deg"] = [float(x) for x in np.asarray(attitude_std_deg, dtype=float).reshape(3)]
    out["initial_std"] = std
    return out


def _apply_observable_initialization(cfg: dict, pva: PVA, meas_seq, imu_path: str, process_cfg: dict, args):
    """Initialize velocity/attitude from available sensors, not from truth.

    Position/clock are handled by WLS before this function. Here velocity is
    estimated from epoch Doppler velocity. By default, attitude can be kept from
    the config/reference initial pose; this avoids silently replacing a known
    initial attitude with an accelerometer-only coarse alignment that may have
    frame/sign ambiguities on converted datasets.
    """
    start_tow = float(process_cfg.get("start_time", meas_seq[0].tow))
    init_cfg = cfg.get("initialization", {})
    yaw_speed_threshold = float(getattr(args, "init_yaw_speed_threshold_mps", init_cfg.get("yaw_speed_threshold_mps", 1.0)))
    static_yaw_std_deg = float(getattr(args, "init_static_yaw_std_deg", init_cfg.get("static_yaw_std_deg", 90.0)))
    moving_yaw_std_deg = float(getattr(args, "init_moving_yaw_std_deg", init_cfg.get("moving_yaw_std_deg", 10.0)))
    roll_pitch_std_deg = float(getattr(args, "init_roll_pitch_std_deg", init_cfg.get("roll_pitch_std_deg", 5.0)))
    fallback_vel_std_mps = float(getattr(args, "init_fallback_velocity_std_mps", init_cfg.get("fallback_velocity_std_mps", 3.0)))
    duration_s = float(getattr(args, "init_align_duration_s", init_cfg.get("align_duration_s", 5.0)))
    attitude_source_cfg = str(init_cfg.get("attitude_source", "")).strip().lower()
    use_config_attitude = bool(init_cfg.get("use_config_attitude", False)) or attitude_source_cfg in {
        "config",
        "yaml",
        "reference",
        "truth",
        "reference_initial",
    }

    vel_init = _estimate_initial_velocity_from_doppler(
        meas_seq,
        pva.pos,
        start_tow=start_tow,
        max_res_norm=float(getattr(args, "doppler_max_res_norm", 10.0)),
    )
    velocity_source = "config_fallback"
    velocity_std = np.full(3, fallback_vel_std_mps, dtype=float)
    if vel_init is not None:
        pva.vel = vel_init["velocity_ned"].copy()
        velocity_source = f"doppler_first_epoch_tow_{vel_init['tow']:.3f}"
        if vel_init["cov_ned"] is not None and np.all(np.isfinite(vel_init["cov_ned"])):
            velocity_std = np.sqrt(np.maximum(np.diag(vel_init["cov_ned"]), 0.01))
    init_velocity_std_override = getattr(args, "init_velocity_std_mps", None)
    if init_velocity_std_override is not None and float(init_velocity_std_override) > 0.0:
        velocity_std = np.full(3, float(init_velocity_std_override), dtype=float)
        velocity_source = f"{velocity_source}_std_override_{float(init_velocity_std_override):.3f}mps"

    speed_h = float(np.linalg.norm(pva.vel[:2]))
    attitude_fit_residual = float("nan")
    reference_att = None
    if attitude_source_cfg in {"reference", "truth", "reference_initial", "imu_pose", "pose", "nearest_pose"}:
        reference_att = _nearest_reference_attitude_from_config(
            cfg,
            tow=start_tow,
            max_dt=float(getattr(args, "max_ref_dt", 0.51)),
        )

    if reference_att is not None:
        _set_attitude_from_euler(pva, reference_att["euler_rad"])
        yaw_source = f"nearest_reference_pose_dt_{reference_att['dt']:.3f}s"
        attitude_source = f"nearest_reference_pose_dt_{reference_att['dt']:.3f}s"
        attitude_std = np.asarray(
            cfg.get("initial_std", {}).get("attitude_rpy_deg", [roll_pitch_std_deg, roll_pitch_std_deg, static_yaw_std_deg]),
            dtype=float,
        ).reshape(3)
        attitude_std_override = None
    elif use_config_attitude:
        yaw_source = "config_reference"
        attitude_source = "config_reference"
        attitude_std = np.asarray(
            cfg.get("initial_std", {}).get("attitude_rpy_deg", [roll_pitch_std_deg, roll_pitch_std_deg, static_yaw_std_deg]),
            dtype=float,
        ).reshape(3)
        attitude_std_override = None
    else:
        yaw_source = "config_weak_prior"
        yaw_rad = float(pva.att.euler[2])
        if speed_h >= yaw_speed_threshold:
            yaw_rad = float(np.arctan2(pva.vel[1], pva.vel[0]))
            if yaw_rad < 0.0:
                yaw_rad += 2.0 * math.pi
            yaw_source = "doppler_course"

        fb_mean = _mean_initial_specific_force(
            imu_path,
            rate_hz=int(process_cfg.get("imu_rate_hz", 100)),
            start_tow=start_tow,
            duration_s=duration_s,
        )
        attitude_source = "config_fallback"
        roll_pitch = np.asarray(pva.att.euler[:2], dtype=float).copy()
        if fb_mean is not None:
            roll_pitch, attitude_fit_residual = _estimate_roll_pitch_from_specific_force(pva.pos, fb_mean[0], yaw_rad)
            attitude_source = f"imu_acc_mean_{fb_mean[1]}_samples"
        _set_attitude_from_euler(pva, np.array([roll_pitch[0], roll_pitch[1], yaw_rad], dtype=float))

        yaw_std = moving_yaw_std_deg if yaw_source == "doppler_course" else static_yaw_std_deg
        attitude_std = np.array([roll_pitch_std_deg, roll_pitch_std_deg, yaw_std], dtype=float)
        attitude_std_override = attitude_std

    cfg_for_cov = _set_initial_std_override(
        cfg,
        velocity_std=velocity_std,
        attitude_std_deg=attitude_std_override,
    )
    info = {
        "velocity_source": velocity_source,
        "velocity_ned": pva.vel.copy(),
        "velocity_std_mps": velocity_std.copy(),
        "speed_h_mps": speed_h,
        "attitude_source": attitude_source,
        "yaw_source": yaw_source,
        "attitude_rpy_deg": np.degrees(pva.att.euler).copy(),
        "attitude_std_deg": attitude_std.copy(),
        "attitude_fit_residual_mps2": attitude_fit_residual,
    }
    return cfg_for_cov, info


def _pseudorange_options_from_args(args) -> dict:
    return {
        "use_paper_weight": bool(args.pr_use_paper_weight),
        "use_paper_covariance": bool(args.pr_use_paper_covariance),
        "pseudorange_sigma_scale": float(args.pr_sigma_scale),
        "use_cn0_elevation_weight": bool(args.pr_use_cn0_elevation_weight),
        "base_pseudorange_sigma_m": float(args.pr_base_sigma_m),
        "min_elevation_deg": float(args.pr_min_elevation_deg),
        "reference_cn0_dbhz": float(args.pr_reference_cn0_dbhz),
        "min_cn0_dbhz": float(args.pr_min_cn0_dbhz),
        "max_cn0_sigma_scale": float(args.pr_max_cn0_sigma_scale),
        "paper_weight_f": float(args.pr_paper_weight_f),
        "paper_weight_t": float(args.pr_paper_weight_t),
        "paper_weight_a": float(args.pr_paper_weight_a),
        "paper_weight_slope": float(args.pr_paper_weight_slope),
        "use_residual_adaptive_weight": bool(args.pr_use_residual_adaptive_weight),
        "residual_adaptive_threshold_sigma": float(args.pr_residual_adaptive_threshold_sigma),
    }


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


def _local_errors(ref, pva: PVA):
    err = Earth.global2local(ref["blh"], pva.pos)
    return err, float(np.linalg.norm(err[:2])), float(np.linalg.norm(err))


def _velocity_errors(ref, pva: PVA):
    ref_vel = np.asarray(ref.get("vel_ned", np.full(3, np.nan)), dtype=float).reshape(3)
    err = np.asarray(pva.vel, dtype=float).reshape(3) - ref_vel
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


def _apply_imu_bias(imu, gyro_bias_radps: np.ndarray, acc_bias_mps2: np.ndarray):
    imu.dtheta = imu.dtheta - np.asarray(gyro_bias_radps, dtype=float).reshape(3) * imu.dt
    imu.dvel = imu.dvel - np.asarray(acc_bias_mps2, dtype=float).reshape(3) * imu.dt
    return imu


def _ecef_cov_to_ned(pos_blh: np.ndarray, cov_ecef: np.ndarray) -> np.ndarray:
    Cne = Earth.cne(pos_blh)
    cov = np.asarray(cov_ecef, dtype=float).reshape(3, 3)
    return Cne.T @ cov @ Cne


def _robust_std(values, fallback: float) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size < 2:
        return float(fallback)
    med = np.median(arr)
    mad = np.median(np.abs(arr - med))
    val = 1.4826 * mad
    if not np.isfinite(val) or val <= 0.0:
        val = np.std(arr)
    if not np.isfinite(val) or val <= 0.0:
        val = fallback
    return float(val)


def _estimate_wls_initialization(meas_seq, initial_xyz: np.ndarray):
    """Use current TC GNSS WLS outputs as the source for position/clock covariance.

    This deliberately avoids loosely-coupled residual weights.  Position and
    clock covariance come from the first valid epoch WLS normal matrix; clock
    drift noise comes from robust differencing of the WLS clock sequence.
    """
    estimates = []
    seed = np.asarray(initial_xyz, dtype=float).reshape(3).copy()
    used_frontend_wls = False
    for meas in meas_seq:
        frontend_xyz = getattr(meas, "frontend_wls_xyz_ecef", None)
        sol = None
        if frontend_xyz is not None:
            sol = solve_dual_clock_preprocessed_fixed_position(meas, frontend_xyz)
            used_frontend_wls = sol is not None
        if sol is None:
            sol = solve_dual_clock_preprocessed_wls(meas, seed)
        if sol is None:
            continue
        estimates.append((float(meas.tow), sol))
        seed = np.asarray(sol["xyz"], dtype=float).reshape(3)

    if not estimates:
        return None

    first_tow, first = estimates[0]
    drift_g = []
    drift_c = []
    clock_step_g = []
    clock_step_c = []
    drift_rw_g = []
    drift_rw_c = []
    prev_tow, prev = estimates[0]
    prev_dg = None
    prev_dc = None
    for tow, sol in estimates[1:]:
        dt = tow - prev_tow
        if dt <= 0.0:
            prev_tow, prev = tow, sol
            continue
        dg = (float(sol["clock_gps_m"]) - float(prev["clock_gps_m"])) / dt
        dc = (float(sol["clock_bds_m"]) - float(prev["clock_bds_m"])) / dt
        drift_g.append(dg)
        drift_c.append(dc)
        clock_step_g.append((float(sol["clock_gps_m"]) - float(prev["clock_gps_m"])) / np.sqrt(dt))
        clock_step_c.append((float(sol["clock_bds_m"]) - float(prev["clock_bds_m"])) / np.sqrt(dt))
        if prev_dg is not None:
            drift_rw_g.append((dg - prev_dg) / np.sqrt(dt))
            drift_rw_c.append((dc - prev_dc) / np.sqrt(dt))
        prev_dg, prev_dc = dg, dc
        prev_tow, prev = tow, sol

    cov = np.asarray(first.get("cov", np.full((5, 5), np.nan)), dtype=float)
    cov_xyz = cov[:3, :3]
    clk_std_g = float(np.sqrt(max(cov[3, 3], 1.0))) if np.isfinite(cov[3, 3]) else 1.0e3
    clk_std_c = float(np.sqrt(max(cov[4, 4], 1.0))) if np.isfinite(cov[4, 4]) else 1.0e3
    drift_std_g = _robust_std(drift_g, 100.0)
    drift_std_c = _robust_std(drift_c, 100.0)
    drift_rw_g = _robust_std(drift_rw_g, drift_std_g)
    drift_rw_c = _robust_std(drift_rw_c, drift_std_c)
    # Receiver clocks in this dataset can be steered/reset by hundreds of km
    # between adjacent epochs.  Model clock bias itself as a data-derived random
    # walk so pseudorange updates absorb clock jumps in clock states, not in
    # attitude/IMU-bias states.
    clock_bias_rw_g = float(np.nanmax(np.abs(clock_step_g))) if clock_step_g else 1.0e3
    clock_bias_rw_c = float(np.nanmax(np.abs(clock_step_c))) if clock_step_c else 1.0e3

    return {
        "tow": first_tow,
        "xyz": np.asarray(first["xyz"], dtype=float).reshape(3),
        "clock_gps_m": float(first["clock_gps_m"]),
        "clock_bds_m": float(first["clock_bds_m"]),
        "cov_xyz": cov_xyz,
        "clock_std_gps_m": clk_std_g,
        "clock_std_bds_m": clk_std_c,
        "clock_drift_std_gps_mps": drift_std_g,
        "clock_drift_std_bds_mps": drift_std_c,
        "clock_bias_rw_gps_m_sqrt_s": clock_bias_rw_g,
        "clock_bias_rw_bds_m_sqrt_s": clock_bias_rw_c,
        "clock_drift_rw_gps_mps_sqrt_s": drift_rw_g,
        "clock_drift_rw_bds_mps_sqrt_s": drift_rw_c,
        "num_wls_epochs": len(estimates),
        "position_source": "frontend_wls_fixed_position" if used_frontend_wls else "python_iterative_wls",
    }


def run_stage3(args):
    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    process_cfg = cfg.get("process", {})
    gnss_cfg = cfg.get("gnss", {})

    imu_path = _resolve_project_path(args.imu or data_cfg["imu_path"])
    gnss_raw_path = _resolve_project_path(args.gnss_raw or data_cfg["gnss_raw_path"])
    doppler_path = _resolve_project_path(args.doppler or data_cfg.get("doppler_path", ""))
    truth_path = _resolve_project_path(args.truth or data_cfg["truth_path"])
    out_dir = _resolve_project_path(args.out_dir or os.path.join(data_cfg.get("output_dir", "./outputs"), "tc_kf_stage3"))
    systems = tuple(args.systems or gnss_cfg.get("systems", ("G", "C")))
    pseudorange_options = _pseudorange_options_from_args(args)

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
    if args.max_epochs is not None:
        meas_seq = meas_seq[: max(0, int(args.max_epochs))]
    if not meas_seq:
        raise RuntimeError("No GNSS measurements in requested time range")
    qc_stats = {
        "enabled": False,
        "raw": sum(len(m.observations) for m in meas_seq),
        "kept": sum(len(m.observations) for m in meas_seq),
        "removed": 0,
        "elevation_removed": 0,
        "residual_removed": 0,
        "failed_wls": 0,
    }
    if args.gnss_min_elevation_deg > 0.0 or args.gnss_postfit_reject_m > 0.0:
        initial_xyz_for_qc = Earth.blh2ecef(_init_pva_from_config(cfg).pos)
        meas_seq, qc_stats = apply_gnss_quality_control(
            meas_seq,
            initial_xyz=initial_xyz_for_qc,
            min_elevation_deg=args.gnss_min_elevation_deg,
            postfit_reject_m=args.gnss_postfit_reject_m,
            qc_iterations=args.gnss_qc_iterations,
            min_observations=5,
        )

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
    clock_drift_gps = 0.0
    clock_drift_bds = 0.0
    wls_init = None
    if bool(gnss_cfg.get("init_from_wls", True)):
        wls_init = _estimate_wls_initialization(meas_seq, Earth.blh2ecef(pva_kf.pos))
        if wls_init is not None:
            pva_kf.pos = Earth.ecef2blh(wls_init["xyz"])
            pva_ins.pos = np.asarray(pva_kf.pos, dtype=float).copy()
            clock_gps = wls_init["clock_gps_m"]
            clock_bds = wls_init["clock_bds_m"]
    cfg_for_cov, observable_init = _apply_observable_initialization(
        cfg,
        pva_kf,
        meas_seq,
        imu_path,
        process_cfg,
        args,
    )
    pva_ins = _copy_pva(pva_kf)
    position_cov_ned = None
    clock_std_gps = args.initial_clock_std_m
    clock_std_bds = args.initial_clock_std_m
    clock_drift_std_gps = args.initial_clock_drift_std_mps
    clock_drift_std_bds = args.initial_clock_drift_std_mps
    if wls_init is not None:
        position_cov_ned = _ecef_cov_to_ned(pva_kf.pos, wls_init["cov_xyz"])
        clock_std_gps = wls_init["clock_std_gps_m"]
        clock_std_bds = wls_init["clock_std_bds_m"]
        clock_drift_std_gps = wls_init["clock_drift_std_gps_mps"]
        clock_drift_std_bds = wls_init["clock_drift_std_bds_mps"]
    P = initial_error_covariance(
        cfg_for_cov,
        clock_std_gps,
        clock_std_bds,
        clock_drift_std_gps,
        clock_drift_std_bds,
        position_cov_ned=position_cov_ned,
    )
    imu_noise = parse_xsens_imu_noise(_resolve_project_path(data_cfg["imu_param_path"]))
    if wls_init is not None:
        imu_noise.clock_bias_rw[:] = [
            wls_init["clock_bias_rw_gps_m_sqrt_s"],
            wls_init["clock_bias_rw_bds_m_sqrt_s"],
        ]
        imu_noise.clock_drift_rw[:] = [
            wls_init["clock_drift_rw_gps_mps_sqrt_s"],
            wls_init["clock_drift_rw_bds_mps_sqrt_s"],
        ]
    else:
        imu_noise.clock_bias_rw[:] = args.clock_bias_rw_m_sqrt_s
        imu_noise.clock_drift_rw[:] = args.clock_drift_rw_mps_sqrt_s

    rows = []
    failed_update = 0
    doppler_update_count = 0
    propagated_imu = 0

    progress = _ProgressPrinter("TC_KF_STAGE3", len(meas_seq), enabled=not bool(args.no_progress))
    progress.update(0)
    for meas_idx, meas in enumerate(meas_seq):
        progress.update(meas_idx)
        while imucur is not None and imucur.time <= meas.tow + args.imu_time_tolerance:
            if imucur.time >= start_tow - args.imu_time_tolerance:
                imupre_corr = _apply_imu_bias(_copy_imu(imupre), gyro_bias, acc_bias)
                imucur_corr = _apply_imu_bias(_copy_imu(imucur), gyro_bias, acc_bias)
                pva_ins = INSMech.insMech(pva_ins, imupre_corr, imucur_corr)
                P = propagate_error_covariance(P, pva_kf, imucur_corr, imu_noise)
                pva_kf = INSMech.insMech(pva_kf, imupre_corr, imucur_corr)
                clock_gps += clock_drift_gps * imucur_corr.dt
                clock_bds += clock_drift_bds * imucur_corr.dt
                propagated_imu += 1
            imupre = imucur
            imucur = imu_loader.next()

        ref, ref_dt = _nearest_reference(ref_rows, meas.tow, args.max_ref_dt)
        if ref is None:
            continue

        upd = pseudorange_error_state_update(
            P, pva_kf, clock_gps, clock_bds, meas, pseudorange_options=pseudorange_options
        )
        if upd is None:
            failed_update += 1
            continue

        P = upd["covariance"]
        pva_kf, clock_gps, clock_bds, gyro_bias, acc_bias, clock_drift_gps, clock_drift_bds = feedback_error_state(
            pva_kf, upd["dx"], clock_gps, clock_bds, gyro_bias, acc_bias, clock_drift_gps, clock_drift_bds
        )

        dop_upd = doppler_velocity_error_state_update(
            P,
            pva_kf,
            meas,
            cov_scale=args.doppler_cov_scale,
            max_frontend_res_norm=args.doppler_max_res_norm,
            velocity_only=not args.doppler_full_error_feedback,
        )
        if dop_upd is not None:
            doppler_update_count += 1
            P = dop_upd["covariance"]
            pva_kf, clock_gps, clock_bds, gyro_bias, acc_bias, clock_drift_gps, clock_drift_bds = feedback_error_state(
                pva_kf, dop_upd["dx"], clock_gps, clock_bds, gyro_bias, acc_bias, clock_drift_gps, clock_drift_bds
            )

        post = pseudorange_error_state_update(
            P, pva_kf, clock_gps, clock_bds, meas, pseudorange_options=pseudorange_options
        )
        postfit_rms = float("nan") if post is None else post["prefit_rms_m"]

        err_ins, err_ins_h, err_ins_3d = _local_errors(ref, pva_ins)
        err_kf, err_kf_h, err_kf_3d = _local_errors(ref, pva_kf)
        vel_err_kf, vel_err_kf_h, vel_err_kf_3d = _velocity_errors(ref, pva_kf)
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
                "kf_vel_err_n_mps": f"{vel_err_kf[0]:.6f}",
                "kf_vel_err_e_mps": f"{vel_err_kf[1]:.6f}",
                "kf_vel_err_d_mps": f"{vel_err_kf[2]:.6f}",
                "kf_vel_err_h_mps": f"{vel_err_kf_h:.6f}",
                "kf_vel_err_3d_mps": f"{vel_err_kf_3d:.6f}",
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
                "clock_drift_gps_mps": f"{clock_drift_gps:.6f}",
                "clock_drift_bds_mps": f"{clock_drift_bds:.6f}",
                "gyro_bias_x_radps": f"{gyro_bias[0]:.9e}",
                "gyro_bias_y_radps": f"{gyro_bias[1]:.9e}",
                "gyro_bias_z_radps": f"{gyro_bias[2]:.9e}",
                "acc_bias_x_mps2": f"{acc_bias[0]:.9e}",
                "acc_bias_y_mps2": f"{acc_bias[1]:.9e}",
                "acc_bias_z_mps2": f"{acc_bias[2]:.9e}",
                "dx_pos_norm_m": f"{np.linalg.norm(upd['dx'][:3]):.6f}",
                "dx_vel_norm_mps": f"{np.linalg.norm(upd['dx'][3:6]):.6f}",
                "dx_att_norm_deg": f"{math.degrees(np.linalg.norm(upd['dx'][6:9])):.6f}",
                "doppler_used_sats": 0 if dop_upd is None else int(dop_upd["used_sats"]),
                "doppler_prefit_rms_mps": "nan" if dop_upd is None else f"{dop_upd['prefit_rms_mps']:.6f}",
                "doppler_postfit_rms_mps": "nan" if dop_upd is None else f"{dop_upd['postfit_rms_mps']:.6f}",
                "doppler_dx_vel_norm_mps": "nan" if dop_upd is None else f"{np.linalg.norm(dop_upd['dx'][3:6]):.6f}",
                "prefit_rms_m": f"{upd['prefit_rms_m']:.6f}",
                "postfit_rms_m": f"{postfit_rms:.6f}",
                "normal_cond": f"{upd['normal_cond']:.6e}",
                }
            )
    progress.finish()

    if not rows:
        raise RuntimeError("Stage 2 produced no updated epochs")

    nav_path = os.path.join(out_dir, "nav_tc_kf_stage3.csv")
    metrics_path = os.path.join(out_dir, "tc_kf_stage3_metrics.csv")
    summary_path = os.path.join(out_dir, "tc_kf_stage3_summary.txt")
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
        {"metric": "doppler_epochs_updated", "value": doppler_update_count, "unit": "epoch"},
        {"metric": "doppler_epochs_skipped", "value": len(rows) - doppler_update_count, "unit": "epoch"},
        {"metric": "ins_err_h_rmse", "value": _rms(numeric["ins_err_h_m"]), "unit": "m"},
        {"metric": "ins_err_3d_rmse", "value": _rms(numeric["ins_err_3d_m"]), "unit": "m"},
        {"metric": "kf_err_h_rmse", "value": _rms(numeric["kf_err_h_m"]), "unit": "m"},
        {"metric": "kf_err_3d_rmse", "value": _rms(numeric["kf_err_3d_m"]), "unit": "m"},
        {"metric": "kf_vel_err_h_rmse", "value": _rms(numeric["kf_vel_err_h_mps"]), "unit": "m/s"},
        {"metric": "kf_vel_err_3d_rmse", "value": _rms(numeric["kf_vel_err_3d_mps"]), "unit": "m/s"},
        {"metric": "kf_err_h_mean", "value": _mean(numeric["kf_err_h_m"]), "unit": "m"},
        {"metric": "kf_err_3d_mean", "value": _mean(numeric["kf_err_3d_m"]), "unit": "m"},
        {"metric": "kf_err_3d_max", "value": _max_abs(numeric["kf_err_3d_m"]), "unit": "m"},
        {"metric": "prefit_rms_mean", "value": _mean(numeric["prefit_rms_m"]), "unit": "m"},
        {"metric": "postfit_rms_mean", "value": _mean(numeric["postfit_rms_m"]), "unit": "m"},
        {"metric": "doppler_prefit_rms_mean", "value": _mean(numeric["doppler_prefit_rms_mps"]), "unit": "m/s"},
        {"metric": "doppler_postfit_rms_mean", "value": _mean(numeric["doppler_postfit_rms_mps"]), "unit": "m/s"},
    ]
    _write_csv(metrics_path, metric_rows, ["metric", "value", "unit"])

    lines = [
        "[TC_KF_STAGE3]",
        f"imu_path={imu_path}",
        f"gnss_raw_path={gnss_raw_path}",
        f"truth_path={truth_path}",
        "chain=INS propagation + 17-state error covariance propagation + pseudorange update + Doppler velocity update",
        "error_state=[dp_n,dv_n,dtheta,dbg,dba,db_G,db_C,dbdot_G,dbdot_C]",
        "residual=meas-(rho+sagnac+b_sys)",
        "doppler_residual=v_doppler_ned-v_ins_ned",
        "R_i=pseudorangeSigma(obs)^2; shared with TC-MHE",
        f"pr_use_paper_weight={args.pr_use_paper_weight}",
        f"pr_use_paper_covariance={args.pr_use_paper_covariance}",
        f"pr_sigma_scale={args.pr_sigma_scale}",
        f"pr_base_sigma_m={args.pr_base_sigma_m}",
        f"pr_min_elevation_deg={args.pr_min_elevation_deg}",
        f"pr_reference_cn0_dbhz={args.pr_reference_cn0_dbhz}",
        f"pr_min_cn0_dbhz={args.pr_min_cn0_dbhz}",
        f"pr_max_cn0_sigma_scale={args.pr_max_cn0_sigma_scale}",
        f"pr_paper_weight_f={args.pr_paper_weight_f}",
        f"pr_paper_weight_t={args.pr_paper_weight_t}",
        f"pr_paper_weight_a={args.pr_paper_weight_a}",
        f"pr_paper_weight_slope={args.pr_paper_weight_slope}",
        f"pr_use_residual_adaptive_weight={args.pr_use_residual_adaptive_weight}",
        f"pr_residual_adaptive_threshold_sigma={args.pr_residual_adaptive_threshold_sigma}",
        "lever_arm_b_m=[0.0,0.0,0.0]",
        f"initial_position_source={wls_init.get('position_source', 'wls_first_valid_epoch') if wls_init is not None else 'config_fallback'}",
        "initial_position_cov_source=first_valid_epoch_wls_covariance" if wls_init is not None else "initial_position_cov_source=config_initial_std_fallback",
        f"initial_velocity_source={observable_init['velocity_source']}",
        f"initial_velocity_ned_mps={observable_init['velocity_ned'].tolist()}",
        f"initial_velocity_std_mps={observable_init['velocity_std_mps'].tolist()}",
        f"initial_speed_h_mps={observable_init['speed_h_mps']:.6f}",
        f"initial_attitude_source={observable_init['attitude_source']}",
        f"initial_yaw_source={observable_init['yaw_source']}",
        f"initial_attitude_rpy_deg={observable_init['attitude_rpy_deg'].tolist()}",
        f"initial_attitude_std_deg={observable_init['attitude_std_deg'].tolist()}",
        f"initial_attitude_fit_residual_mps2={observable_init['attitude_fit_residual_mps2']:.9f}",
        "clock_noise_source=wls_clock_steps_for_bias_rw_and_wls_clock_drift_differences" if wls_init is not None else "clock_noise_source=cli_fallback",
        f"wls_init={wls_init is not None}",
        f"wls_init_epochs={0 if wls_init is None else wls_init['num_wls_epochs']}",
        f"initial_clock_std_m={[clock_std_gps, clock_std_bds]}",
        f"initial_clock_drift_std_mps={[clock_drift_std_gps, clock_drift_std_bds]}",
        f"clock_bias_rw_m_sqrt_s={imu_noise.clock_bias_rw.tolist()}",
        f"clock_drift_rw_mps_sqrt_s={imu_noise.clock_drift_rw.tolist()}",
        f"imu_noise_gyro={imu_noise.gyro_noise.tolist()}",
        f"imu_noise_acc={imu_noise.acc_noise.tolist()}",
        f"imu_rw_gyro_bias={imu_noise.gyro_bias_rw.tolist()}",
        f"imu_rw_acc_bias={imu_noise.acc_bias_rw.tolist()}",
        f"start_tow={start_tow:.3f}",
        f"end_tow={end_tow:.3f}",
        f"epochs_loaded={len(meas_seq)}",
        f"epochs_updated={len(rows)}",
        f"imu_steps_propagated={propagated_imu}",
        f"epochs_failed_update={failed_update}",
        f"gnss_qc_enabled={qc_stats.get('enabled', False)}",
        f"gnss_qc_min_elevation_deg={args.gnss_min_elevation_deg:.3f}",
        f"gnss_qc_postfit_reject_m={args.gnss_postfit_reject_m:.3f}",
        f"gnss_qc_raw_obs={qc_stats.get('raw', 0)}",
        f"gnss_qc_kept_obs={qc_stats.get('kept', 0)}",
        f"gnss_qc_removed_obs={qc_stats.get('removed', 0)}",
        f"gnss_qc_elevation_removed={qc_stats.get('elevation_removed', 0)}",
        f"gnss_qc_residual_removed={qc_stats.get('residual_removed', 0)}",
        f"gnss_qc_failed_wls={qc_stats.get('failed_wls', 0)}",
        f"doppler_epochs_updated={doppler_update_count}",
        f"doppler_epochs_skipped={len(rows) - doppler_update_count}",
        f"doppler_cov_scale={args.doppler_cov_scale}",
        f"doppler_max_res_norm={args.doppler_max_res_norm}",
        f"doppler_velocity_only={not args.doppler_full_error_feedback}",
        f"estimate_static_imu_bias={args.estimate_static_imu_bias}",
        f"static_bias_samples={bias_samples}",
        f"gyro_bias_radps={gyro_bias.tolist()}",
        f"gyro_bias_dph={(np.degrees(gyro_bias) * 3600.0).tolist()}",
        f"acc_bias_mps2={acc_bias.tolist()}",
        f"clock_drift_mps={[clock_drift_gps, clock_drift_bds]}",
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
    parser = argparse.ArgumentParser(description="Run Stage 3 TC-KF: full error-state propagation + pseudorange update.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--imu", default=None)
    parser.add_argument("--gnss-raw", default=None)
    parser.add_argument("--doppler", default=None)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--initial-position-std-m", type=float, default=30.0)
    parser.add_argument("--initial-clock-std-m", type=float, default=1.0e6)
    parser.add_argument("--initial-clock-drift-std-mps", type=float, default=100.0)
    parser.add_argument("--clock-bias-rw-m-sqrt-s", type=float, default=0.0)
    parser.add_argument("--clock-drift-rw-mps-sqrt-s", type=float, default=100.0)
    parser.add_argument("--doppler-cov-scale", type=float, default=25.0)
    parser.add_argument("--doppler-max-res-norm", type=float, default=10.0)
    parser.add_argument("--doppler-full-error-feedback", action="store_true")
    parser.add_argument("--pr-use-paper-weight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pr-use-paper-covariance", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pr-use-cn0-elevation-weight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pr-sigma-scale", type=float, default=1.0)
    parser.add_argument("--pr-base-sigma-m", type=float, default=5.0)
    parser.add_argument("--pr-min-elevation-deg", type=float, default=5.0)
    parser.add_argument("--pr-reference-cn0-dbhz", type=float, default=45.0)
    parser.add_argument("--pr-min-cn0-dbhz", type=float, default=20.0)
    parser.add_argument("--pr-max-cn0-sigma-scale", type=float, default=10.0)
    parser.add_argument("--pr-paper-weight-f", type=float, default=10.0)
    parser.add_argument("--pr-paper-weight-t", type=float, default=45.0)
    parser.add_argument("--pr-paper-weight-a", type=float, default=30.0)
    parser.add_argument("--pr-paper-weight-slope", type=float, default=32.0)
    parser.add_argument("--pr-use-residual-adaptive-weight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pr-residual-adaptive-threshold-sigma", type=float, default=3.0)
    parser.add_argument("--gnss-min-elevation-deg", type=float, default=0.0)
    parser.add_argument("--gnss-postfit-reject-m", type=float, default=0.0)
    parser.add_argument("--gnss-qc-iterations", type=int, default=2)
    parser.add_argument("--imu-time-tolerance", type=float, default=0.002)
    parser.add_argument("--estimate-static-imu-bias", action="store_true")
    parser.add_argument("--static-bias-duration-s", type=float, default=30.0)
    parser.add_argument("--init-align-duration-s", type=float, default=5.0)
    parser.add_argument("--init-yaw-speed-threshold-mps", type=float, default=1.0)
    parser.add_argument("--init-static-yaw-std-deg", type=float, default=90.0)
    parser.add_argument("--init-moving-yaw-std-deg", type=float, default=10.0)
    parser.add_argument("--init-roll-pitch-std-deg", type=float, default=5.0)
    parser.add_argument("--init-fallback-velocity-std-mps", type=float, default=3.0)
    parser.add_argument(
        "--init-velocity-std-mps",
        type=float,
        default=None,
        help="Optional ablation override for the initial velocity covariance standard deviation.",
    )
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--end-tow", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    summary_path, lines = run_stage3(args)
    _print_run_summary("TC_KF_STAGE3", "KF", summary_path, lines)


if __name__ == "__main__":
    main()
