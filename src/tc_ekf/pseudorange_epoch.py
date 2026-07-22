#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Single-epoch tightly-coupled pseudorange EKF update.

State convention:
    x = [receiver_ecef_x, receiver_ecef_y, receiver_ecef_z, gps_clock_m, bds_clock_m]

Measurement convention:
    residual = measured_corrected_pseudorange - (rho + sagnac + clock_sys)

The measurement covariance uses the same shared pseudorangeSigma() model as
the closed-loop TC-EKF and TC-MHE paths.
"""

from __future__ import annotations

import numpy as np

from gnss.residual import predict_corrected_pseudorange_m
from gnss.weighting import adaptive_pseudorange_sigma_cpp, pseudorange_sigma_cpp


def _is_gps(sys_name: str) -> bool:
    return sys_name in ("G", "GPS")


def build_pseudorange_linearization(state: np.ndarray, measurement, pseudorange_options: dict | None = None):
    """Build innovation, Jacobian, and covariance for one GNSS epoch."""
    state = np.asarray(state, dtype=float).reshape(5)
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

        diff = state[:3] - sat_xyz
        rho = float(np.linalg.norm(diff))
        if rho <= 1.0:
            continue

        pred = predict_corrected_pseudorange_m(
            state[:3],
            obs,
            clock_gps_m=float(state[3]),
            clock_bds_m=float(state[4]),
        )
        if not np.isfinite(pred):
            continue
        sigma = adaptive_pseudorange_sigma_cpp(base_sigma, pr - pred, **opts)

        h = np.zeros(5, dtype=float)
        h[:3] = diff / rho
        if _is_gps(getattr(obs, "sys", "")):
            h[3] = 1.0
        else:
            h[4] = 1.0

        rows.append(h)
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


def pseudorange_ekf_update(
    state: np.ndarray,
    covariance: np.ndarray,
    measurement,
    joseph: bool = True,
    pseudorange_options: dict | None = None,
):
    """Apply one EKF pseudorange update for a single epoch."""
    x = np.asarray(state, dtype=float).reshape(5).copy()
    P = np.asarray(covariance, dtype=float).reshape(5, 5).copy()

    lin = build_pseudorange_linearization(x, measurement, pseudorange_options=pseudorange_options)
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
    x_new = x + dx

    I = np.eye(5)
    if joseph:
        IKH = I - K @ H
        P_new = IKH @ P @ IKH.T + K @ R @ K.T
    else:
        P_new = (I - K @ H) @ P
    P_new = 0.5 * (P_new + P_new.T)

    post = build_pseudorange_linearization(x_new, measurement, pseudorange_options=pseudorange_options)
    postfit = post["innovation"] if post is not None else np.asarray([], dtype=float)

    try:
        normal = H.T @ np.linalg.solve(R, H)
        normal_cond = float(np.linalg.cond(normal))
    except np.linalg.LinAlgError:
        normal_cond = float("nan")

    return {
        "state": x_new,
        "covariance": P_new,
        "dx": dx,
        "num_obs": len(lin["used_obs"]),
        "prefit_rms_m": float(np.sqrt(np.mean(y * y))),
        "postfit_rms_m": float(np.sqrt(np.mean(postfit * postfit))) if postfit.size else float("nan"),
        "prefit_max_abs_m": float(np.max(np.abs(y))),
        "postfit_max_abs_m": float(np.max(np.abs(postfit))) if postfit.size else float("nan"),
        "normal_cond": normal_cond,
    }
