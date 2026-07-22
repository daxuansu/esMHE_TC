#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Error-state propagation and pseudorange update for TC GNSS/INS EKF.

State convention:
    dx = [dp_n, dv_n, dtheta_n, dbg_b, dba_b, db_G, db_C]

where position/velocity/attitude errors are in the local NED navigation frame,
IMU bias errors are in the body frame, clock bias errors are in metres, and
the receiver clocks follow a weak random-walk model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.earth import Earth
from common.rotation import RotationUtils as RU
from gnss.residual import predict_corrected_pseudorange_m
from gnss.weighting import adaptive_pseudorange_sigma_cpp, pseudorange_sigma_cpp


IDX_P = slice(0, 3)
IDX_V = slice(3, 6)
IDX_THETA = slice(6, 9)
IDX_BG = slice(9, 12)
IDX_BA = slice(12, 15)
IDX_CLK_G = 15
IDX_CLK_C = 16
ERR_STATE_SIZE = 17


@dataclass
class ImuNoise:
    gyro_noise: np.ndarray
    acc_noise: np.ndarray
    gyro_bias_rw: np.ndarray
    acc_bias_rw: np.ndarray
    clock_bias_rw: np.ndarray
    clock_drift_rw: np.ndarray


def is_gps(sys_name: str) -> bool:
    return sys_name in ("G", "GPS")


def parse_xsens_imu_noise(path: str) -> ImuNoise:
    """Parse the official Xsens YAML noise fields without requiring OpenCV YAML.

    The file uses OpenCV's ``%YAML:1.0`` header, which PyYAML does not accept
    directly. The quantities are already SI:
        gyr_n: rad/s/sqrt(Hz)
        gyr_w: rad/s^2/sqrt(Hz)
        acc_n: m/s^2/sqrt(Hz)
        acc_w: m/s^3/sqrt(Hz)
    """
    values = {}
    with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key in ("gyr_n", "gyr_w", "acc_n", "acc_w"):
                try:
                    values.setdefault(key, []).append(float(val))
                except ValueError:
                    pass

    def axis_values(key: str, fallback: float) -> np.ndarray:
        vals = values.get(key, [])
        if len(vals) >= 4:
            return np.asarray(vals[1:4], dtype=float)
        if len(vals) >= 1:
            return np.full(3, float(vals[0]), dtype=float)
        return np.full(3, float(fallback), dtype=float)

    return ImuNoise(
        gyro_noise=axis_values("gyr_n", 7.5e-3),
        acc_noise=axis_values("acc_n", 8.0e-3),
        gyro_bias_rw=axis_values("gyr_w", 8.5e-5),
        acc_bias_rw=axis_values("acc_w", 1.2e-4),
        clock_bias_rw=np.array([0.0, 0.0], dtype=float),
        # Kept only for script compatibility; clock drift is no longer an error-state variable.
        clock_drift_rw=np.array([100.0, 100.0], dtype=float),
    )


def initial_error_covariance(
    cfg: dict,
    clock_std_gps_m: float,
    clock_std_bds_m: float,
    clock_drift_std_gps_mps: float = 100.0,
    clock_drift_std_bds_mps: float = 100.0,
    position_cov_ned: np.ndarray | None = None,
) -> np.ndarray:
    std_cfg = cfg.get("initial_std", {})
    P = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE), dtype=float)
    pos = np.asarray(std_cfg.get("position_ned_m", [30.0, 30.0, 30.0]), dtype=float)
    vel = np.asarray(std_cfg.get("velocity_ned_mps", [1.0, 1.0, 1.0]), dtype=float)
    att = np.radians(np.asarray(std_cfg.get("attitude_rpy_deg", [5.0, 5.0, 10.0]), dtype=float))
    bg = np.radians(np.asarray(std_cfg.get("gyro_bias_dph", [50.0, 50.0, 50.0]), dtype=float) / 3600.0)
    ba = np.asarray(std_cfg.get("acc_bias_mgal", [250.0, 250.0, 250.0]), dtype=float) * 1.0e-5
    std = np.r_[
        pos,
        vel,
        att,
        bg,
        ba,
        [clock_std_gps_m, clock_std_bds_m],
    ]
    np.fill_diagonal(P, std * std)
    if position_cov_ned is not None:
        cov = np.asarray(position_cov_ned, dtype=float).reshape(3, 3)
        if np.all(np.isfinite(cov)):
            P[IDX_P, IDX_P] = 0.5 * (cov + cov.T)
    return P


def _ned_velocity_dynamics(pos: np.ndarray, vel: np.ndarray, Cbn: np.ndarray, fb: np.ndarray) -> np.ndarray:
    rmn = Earth.meridianPrimeVerticalRadius(float(pos[0]))
    wie_n = Earth.iewn(float(pos[0]))
    wen_n = Earth.enwn(rmn, pos, vel)
    gravity_n = np.array([0.0, 0.0, Earth.gravity(pos)], dtype=float)
    return Cbn @ fb + gravity_n - np.cross(2.0 * wie_n + wen_n, vel)


def _ned_attitude_rate(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    rmn = Earth.meridianPrimeVerticalRadius(float(pos[0]))
    return Earth.iewn(float(pos[0])) + Earth.enwn(rmn, pos, vel)


def _finite_difference_local_position_jac(fn, pos: np.ndarray, step_m: float = 0.1) -> np.ndarray:
    """Jacobian of a vector function wrt local NED position perturbation."""
    y0 = np.asarray(fn(pos), dtype=float).reshape(-1)
    J = np.zeros((y0.size, 3), dtype=float)
    for i in range(3):
        d = np.zeros(3, dtype=float)
        d[i] = step_m
        yp = np.asarray(fn(Earth.local2global(pos, d)), dtype=float).reshape(-1)
        ym = np.asarray(fn(Earth.local2global(pos, -d)), dtype=float).reshape(-1)
        J[:, i] = (yp - ym) / (2.0 * step_m)
    return J


def _finite_difference_velocity_jac(fn, vel: np.ndarray, step_mps: float = 0.01) -> np.ndarray:
    y0 = np.asarray(fn(vel), dtype=float).reshape(-1)
    J = np.zeros((y0.size, 3), dtype=float)
    for i in range(3):
        d = np.zeros(3, dtype=float)
        d[i] = step_mps
        yp = np.asarray(fn(vel + d), dtype=float).reshape(-1)
        ym = np.asarray(fn(vel - d), dtype=float).reshape(-1)
        J[:, i] = (yp - ym) / (2.0 * step_mps)
    return J


def compute_error_transition_and_noise(pva, imu_corr, noise: ImuNoise):
    """Return one-IMU-step 17-state transition and discrete process noise.

    MHE needs the same small-step model as EKF, but accumulated between GNSS
    nodes as a process factor.  Keeping this in one function prevents the EKF
    and MHE dynamics from silently drifting apart.
    """
    dt = max(float(imu_corr.dt), 0.0)
    if dt <= 0.0:
        return np.eye(ERR_STATE_SIZE), np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE), dtype=float)

    F = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE), dtype=float)
    F[IDX_P, IDX_V] = np.eye(3)

    pos = np.asarray(pva.pos, dtype=float).reshape(3)
    vel = np.asarray(pva.vel, dtype=float).reshape(3)
    fb = np.asarray(imu_corr.dvel, dtype=float).reshape(3) / dt
    wb = np.asarray(imu_corr.dtheta, dtype=float).reshape(3) / dt
    Cbn = np.asarray(pva.att.cbn, dtype=float).reshape(3, 3)
    rmn = Earth.meridianPrimeVerticalRadius(float(pos[0]))
    wie_n = Earth.iewn(float(pos[0]))
    wen_n = Earth.enwn(rmn, pos, vel)
    win_n = wie_n + wen_n
    gcc_n = 2.0 * wie_n + wen_n

    F[IDX_V, IDX_P] = _finite_difference_local_position_jac(
        lambda p: _ned_velocity_dynamics(p, vel, Cbn, fb), pos
    )
    F[IDX_V, IDX_V] = _finite_difference_velocity_jac(
        lambda v: _ned_velocity_dynamics(pos, v, Cbn, fb), vel
    )
    F[IDX_V, IDX_THETA] = RU.skewSymmetric(Cbn @ fb)
    F[IDX_V, IDX_BA] = -Cbn

    F[IDX_THETA, IDX_P] = -_finite_difference_local_position_jac(
        lambda p: _ned_attitude_rate(p, vel), pos
    )
    F[IDX_THETA, IDX_V] = -_finite_difference_velocity_jac(
        lambda v: _ned_attitude_rate(pos, v), vel
    )
    F[IDX_THETA, IDX_THETA] = -RU.skewSymmetric(wb - Cbn.T @ win_n)
    F[IDX_THETA, IDX_BG] = Cbn
    Phi = np.eye(ERR_STATE_SIZE) + F * dt

    G = np.zeros((ERR_STATE_SIZE, 14), dtype=float)
    G[IDX_THETA, 0:3] = -Cbn
    G[IDX_V, 3:6] = Cbn
    G[IDX_BG, 6:9] = np.eye(3)
    G[IDX_BA, 9:12] = np.eye(3)
    G[IDX_CLK_G, 12] = 1.0
    G[IDX_CLK_C, 13] = 1.0

    q = np.r_[
        noise.gyro_noise**2,
        noise.acc_noise**2,
        noise.gyro_bias_rw**2,
        noise.acc_bias_rw**2,
        noise.clock_bias_rw**2,
    ]
    Qd = G @ np.diag(q) @ G.T * dt
    Qd = 0.5 * (Qd + Qd.T)
    return Phi, Qd


def propagate_error_covariance(P: np.ndarray, pva, imu_corr, noise: ImuNoise) -> np.ndarray:
    """Propagate the 17-state error covariance through one IMU interval."""
    Phi, Qd = compute_error_transition_and_noise(pva, imu_corr, noise)
    P_new = Phi @ P @ Phi.T + Qd
    return 0.5 * (P_new + P_new.T)


def build_tc_pseudorange_error_linearization(
    pva,
    clock_gps_m: float,
    clock_bds_m: float,
    measurement,
    pseudorange_options: dict | None = None,
):
    rec_xyz = Earth.blh2ecef(pva.pos)
    Cne = Earth.cne(pva.pos)
    rows = []
    innovations = []
    variances = []
    used_obs = []
    opts = dict(pseudorange_options or {})

    for obs in getattr(measurement, "observations", []):
        sat_xyz = np.asarray(getattr(obs, "sat_xyz", np.full(3, np.nan)), dtype=float).reshape(3)
        pr = float(getattr(obs, "pseudorange", np.nan))
        base_sigma = pseudorange_sigma_cpp(obs, **opts)
        if not (np.all(np.isfinite(sat_xyz)) and np.isfinite(pr) and np.isfinite(base_sigma) and base_sigma > 0.0):
            continue

        diff = rec_xyz - sat_xyz
        rho = float(np.linalg.norm(diff))
        if rho <= 1.0:
            continue

        pred = predict_corrected_pseudorange_m(
            rec_xyz,
            obs,
            clock_gps_m=clock_gps_m,
            clock_bds_m=clock_bds_m,
        )
        if not np.isfinite(pred):
            continue
        sigma = adaptive_pseudorange_sigma_cpp(base_sigma, pr - pred, **opts)

        los_e = diff / rho
        H = np.zeros(ERR_STATE_SIZE, dtype=float)
        # innovation = meas - pred ~= H * dx.
        # pred position perturbation is los_e^T Cne dp_n, so the correction
        # that explains a positive innovation has the positive line-of-sight
        # Jacobian here.
        H[IDX_P] = los_e @ Cne
        if is_gps(getattr(obs, "sys", "")):
            H[IDX_CLK_G] = 1.0
        else:
            H[IDX_CLK_C] = 1.0

        rows.append(H)
        innovations.append(pr - pred)
        variances.append(sigma * sigma)
        used_obs.append(obs)

    if len(rows) < 5:
        return None
    return {
        "H": np.asarray(rows, dtype=float),
        "innovation": np.asarray(innovations, dtype=float),
        "R": np.diag(np.asarray(variances, dtype=float)),
        "used_obs": used_obs,
    }


def pseudorange_error_state_update(
    P: np.ndarray,
    pva,
    clock_gps_m: float,
    clock_bds_m: float,
    measurement,
    pseudorange_options: dict | None = None,
):
    lin = build_tc_pseudorange_error_linearization(
        pva, clock_gps_m, clock_bds_m, measurement, pseudorange_options=pseudorange_options
    )
    if lin is None:
        return None

    H = lin["H"]
    y = lin["innovation"]
    R = lin["R"]
    S = H @ P @ H.T + R
    try:
        K = np.linalg.solve(S, H @ P).T
    except np.linalg.LinAlgError:
        K = P @ H.T @ np.linalg.pinv(S)

    dx = K @ y
    I = np.eye(ERR_STATE_SIZE)
    IKH = I - K @ H
    P_new = IKH @ P @ IKH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)

    try:
        normal = H.T @ np.linalg.solve(R, H)
        normal_cond = float(np.linalg.cond(normal))
    except np.linalg.LinAlgError:
        normal_cond = float("nan")

    return {
        "dx": dx,
        "covariance": P_new,
        "num_obs": len(lin["used_obs"]),
        "prefit_rms_m": float(np.sqrt(np.mean(y * y))),
        "prefit_max_abs_m": float(np.max(np.abs(y))),
        "normal_cond": normal_cond,
    }


def doppler_velocity_error_state_update(
    P: np.ndarray,
    pva,
    measurement,
    cov_scale: float = 25.0,
    max_frontend_res_norm: float = 10.0,
    velocity_only: bool = True,
):
    """Update velocity error state with epoch-level Doppler velocity.

    The frontend has already solved an epoch Doppler velocity in ECEF. This
    factor uses it as a velocity observation:

        z_v^n = C_n^e v_doppler^e
        innovation = z_v^n - v_ins^n ~= I * dv_n
    """
    vel_e = getattr(measurement, "doppler_velocity_ecef", None)
    cov_e = getattr(measurement, "doppler_cov", None)
    used_sats = int(getattr(measurement, "doppler_used_sats", 0) or 0)
    frontend_res_norm = float(getattr(measurement, "doppler_res_norm", np.nan))
    if vel_e is None or cov_e is None or used_sats < 4:
        return None
    if np.isfinite(frontend_res_norm) and frontend_res_norm > float(max_frontend_res_norm):
        return None

    vel_e = np.asarray(vel_e, dtype=float).reshape(3)
    cov_e = np.asarray(cov_e, dtype=float).reshape(3, 3) * max(float(cov_scale), 1.0)
    if not (np.all(np.isfinite(vel_e)) and np.all(np.isfinite(cov_e))):
        return None

    Cne = Earth.cne(pva.pos)
    vel_n = Cne.T @ vel_e
    R = Cne.T @ cov_e @ Cne
    R = 0.5 * (R + R.T)
    # Keep the factor numerically sane if the LS covariance is near singular.
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.maximum(eigvals, 0.25)  # at least 0.5 m/s std per principal axis
    R = eigvecs @ np.diag(eigvals) @ eigvecs.T

    y = vel_n - np.asarray(pva.vel, dtype=float).reshape(3)
    H = np.zeros((3, ERR_STATE_SIZE), dtype=float)
    H[:, IDX_V] = np.eye(3)

    P_update = P.copy()
    if velocity_only:
        P_update = np.zeros_like(P)
        P_update[IDX_V, IDX_V] = P[IDX_V, IDX_V]

    S = H @ P_update @ H.T + R
    try:
        K = np.linalg.solve(S, H @ P_update).T
    except np.linalg.LinAlgError:
        K = P_update @ H.T @ np.linalg.pinv(S)

    dx = K @ y
    I = np.eye(ERR_STATE_SIZE)
    IKH = I - K @ H
    P_new = IKH @ P @ IKH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)

    post = y - H @ dx
    return {
        "dx": dx,
        "covariance": P_new,
        "doppler_velocity_ned": vel_n,
        "doppler_R_ned": R,
        "used_sats": used_sats,
        "prefit_rms_mps": float(np.sqrt(np.mean(y * y))),
        "postfit_rms_mps": float(np.sqrt(np.mean(post * post))),
        "prefit_norm_mps": float(np.linalg.norm(y)),
        "postfit_norm_mps": float(np.linalg.norm(post)),
    }


def feedback_error_state(
    pva,
    dx: np.ndarray,
    clock_gps_m: float,
    clock_bds_m: float,
    gyro_bias,
    acc_bias,
    clock_drift_gps_mps: float = 0.0,
    clock_drift_bds_mps: float = 0.0,
):
    dx = np.asarray(dx, dtype=float).reshape(ERR_STATE_SIZE)
    pva.pos = Earth.local2global(pva.pos, dx[IDX_P])
    pva.vel = pva.vel + dx[IDX_V]

    dtheta = dx[IDX_THETA]
    pva.att.cbn = (np.eye(3) - RU.skewSymmetric(dtheta)) @ pva.att.cbn
    # Re-orthogonalize after first-order attitude feedback.
    u, _, vt = np.linalg.svd(pva.att.cbn)
    pva.att.cbn = u @ vt
    pva.att.qbn = RU.matrix2quaternion(pva.att.cbn)
    pva.att.euler = RU.matrix2euler(pva.att.cbn)

    gyro_bias = np.asarray(gyro_bias, dtype=float).reshape(3) + dx[IDX_BG]
    acc_bias = np.asarray(acc_bias, dtype=float).reshape(3) + dx[IDX_BA]
    clock_gps_m = float(clock_gps_m + dx[IDX_CLK_G])
    clock_bds_m = float(clock_bds_m + dx[IDX_CLK_C])
    return pva, clock_gps_m, clock_bds_m, gyro_bias, acc_bias, clock_drift_gps_mps, clock_drift_bds_mps
