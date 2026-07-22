#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Residual utilities for the experimental frozen-nominal TC-MHE stage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix

from common.earth import Earth
from common.rotation import RotationUtils as RU
from gnss.residual import predict_corrected_pseudorange_m
from gnss.weighting import (
    adaptive_pseudorange_jacobian_scale_cpp,
    adaptive_pseudorange_sigma_cpp,
    pseudorange_sigma_cpp,
)
from tc_ekf.error_state import (
    ERR_STATE_SIZE,
    IDX_BA,
    IDX_BG,
    IDX_CLK_C,
    IDX_CLK_G,
    IDX_P,
    IDX_THETA,
    IDX_V,
)


@dataclass
class FrozenMheNode:
    tow: float
    measurement: object
    pva: object
    covariance: np.ndarray
    clock_gps_m: float
    clock_bds_m: float
    clock_drift_gps_mps: float
    clock_drift_bds_mps: float
    gyro_bias_radps: np.ndarray
    acc_bias_mps2: np.ndarray


@dataclass
class FrozenMheEdge:
    from_index: int
    to_index: int
    phi: np.ndarray
    q: np.ndarray
    imu_steps: int


INS_ERROR_STATE_SIZE = 15

# These scales only condition the eigendecomposition used to regularize Q_acc.
# Without eigenvalue clipping, the scaled and unscaled Mahalanobis costs are
# exactly equivalent.  Clock states are deliberately excluded because their
# nominal values are independently re-estimated at every GNSS epoch.
_Q_ACC_INS_STATE_SCALE = np.r_[
    np.full(3, 1.0),       # position [m]
    np.full(3, 1.0),       # velocity [m/s]
    np.full(3, 1.0e-2),    # attitude [rad]
    np.full(3, 1.0e-4),    # gyro bias [rad/s]
    np.full(3, 1.0e-2),    # accelerometer bias [m/s^2]
]


def _safe_cholesky_information(cov: np.ndarray, variance_floor: float = 1.0e-12) -> np.ndarray:
    """Return upper square-root information L such that ||L r||^2 = r^T P^-1 r."""
    cov = 0.5 * (np.asarray(cov, dtype=float) + np.asarray(cov, dtype=float).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, float(variance_floor))
    return np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T


def _apply_error_to_node(node: FrozenMheNode, dx: np.ndarray):
    dx = np.asarray(dx, dtype=float).reshape(ERR_STATE_SIZE)
    pos = Earth.local2global(node.pva.pos, dx[IDX_P])
    vel = np.asarray(node.pva.vel, dtype=float).reshape(3) + dx[IDX_V]
    dtheta = dx[IDX_THETA]
    cbn = (np.eye(3) - RU.skewSymmetric(dtheta)) @ np.asarray(node.pva.att.cbn, dtype=float).reshape(3, 3)
    u, _, vt = np.linalg.svd(cbn)
    cbn = u @ vt
    return {
        "pos": pos,
        "ecef": Earth.blh2ecef(pos),
        "vel": vel,
        "cbn": cbn,
        "gyro_bias": np.asarray(node.gyro_bias_radps, dtype=float).reshape(3) + dx[IDX_BG],
        "acc_bias": np.asarray(node.acc_bias_mps2, dtype=float).reshape(3) + dx[IDX_BA],
        "clock_gps": float(node.clock_gps_m + dx[IDX_CLK_G]),
        "clock_bds": float(node.clock_bds_m + dx[IDX_CLK_C]),
        "clock_drift_gps": float(node.clock_drift_gps_mps),
        "clock_drift_bds": float(node.clock_drift_bds_mps),
    }


def _split_dx(dx_flat: np.ndarray, num_nodes: int) -> np.ndarray:
    return np.asarray(dx_flat, dtype=float).reshape(num_nodes, ERR_STATE_SIZE)


def _doppler_sigma_cpp(meas, default_sigma_mps: float) -> float:
    sigma = float(default_sigma_mps)
    epoch_sigma = float(getattr(meas, "doppler_velocity_std_mps", np.nan))
    if np.isfinite(epoch_sigma) and epoch_sigma > 0.0:
        sigma = max(sigma, epoch_sigma)
    return max(sigma, 1.0e-3)


def _doppler_sqrt_information(meas, default_sigma_mps: float, cov_scale: float = 25.0) -> np.ndarray:
    """C++ TC-MHE Doppler weighting: scalar max(config sigma, epoch sigma)."""
    sigma = _doppler_sigma_cpp(meas, default_sigma_mps)
    return np.eye(3) / sigma


def _robust_residual_scale(value: float, loss: str = "none", f_scale: float = 1.0) -> float:
    """Return residual multiplier for a scalar robust cost.

    The residual value is already dimensionless after measurement whitening.
    ``scale * value`` gives a scalar residual whose squared loss matches the
    requested robust cost.  The Jacobian uses the same IRLS-style multiplier,
    which keeps the implementation local to the pseudorange factor.
    """
    loss = str(loss or "none").lower()
    if loss in ("none", "linear"):
        return 1.0
    z = float(value)
    if not np.isfinite(z):
        return 1.0
    f = max(float(f_scale), 1.0e-12)
    s = (z / f) ** 2
    if s <= 1.0e-24:
        return 1.0
    if loss == "huber":
        rho = s if s <= 1.0 else 2.0 * np.sqrt(s) - 1.0
    elif loss == "soft_l1":
        rho = 2.0 * (np.sqrt(1.0 + s) - 1.0)
    elif loss == "cauchy":
        rho = np.log1p(s)
    elif loss == "arctan":
        rho = np.arctan(s)
    else:
        return 1.0
    transformed_abs = f * np.sqrt(max(float(rho), 0.0))
    return float(transformed_abs / max(abs(z), 1.0e-12))


def _split_pseudorange_options(pseudorange_options: dict | None):
    opts = dict(pseudorange_options or {})
    robust_loss = opts.pop("robust_loss", "none")
    robust_f_scale = float(opts.pop("robust_f_scale", 1.0))
    adaptive_opts = {
        "use_residual_adaptive_weight": bool(opts.pop("use_residual_adaptive_weight", True)),
        "residual_adaptive_threshold_sigma": float(opts.pop("residual_adaptive_threshold_sigma", 3.0)),
    }
    return opts, adaptive_opts, robust_loss, robust_f_scale


def pseudorange_residuals(nodes: list[FrozenMheNode], dx_nodes: np.ndarray, pseudorange_options: dict | None = None):
    residuals = []
    raw = []
    opts, adaptive_opts, robust_loss, robust_f_scale = _split_pseudorange_options(pseudorange_options)
    for node, dx in zip(nodes, dx_nodes):
        state = _apply_error_to_node(node, dx)
        for obs in getattr(node.measurement, "observations", []):
            base_sigma = pseudorange_sigma_cpp(obs, **opts)
            if not np.isfinite(base_sigma) or base_sigma <= 0.0:
                continue
            pred = predict_corrected_pseudorange_m(
                state["ecef"],
                obs,
                clock_gps_m=state["clock_gps"],
                clock_bds_m=state["clock_bds"],
            )
            meas = float(getattr(obs, "pseudorange", np.nan))
            if not (np.isfinite(pred) and np.isfinite(meas)):
                continue
            r = pred - meas
            sigma = adaptive_pseudorange_sigma_cpp(base_sigma, r, **adaptive_opts)
            raw.append(r)
            z = r / sigma
            residuals.append(_robust_residual_scale(z, robust_loss, robust_f_scale) * z)
    return np.asarray(residuals, dtype=float), np.asarray(raw, dtype=float)


def _cpp_dynamics_sigma(edge: FrozenMheEdge, nodes: list[FrozenMheNode], options: dict | None = None) -> np.ndarray:
    opts = dict(options or {})
    dt = 1.0
    try:
        dt = float(nodes[int(edge.to_index)].tow - nodes[int(edge.from_index)].tow)
    except Exception:
        dt = 1.0
    dt = max(dt, 1.0e-3)
    sqrt_dt = np.sqrt(dt)
    sigma = np.full(ERR_STATE_SIZE, 1.0e6, dtype=float)
    sigma[IDX_P] = float(opts.get("motion_position_std_m", 0.3))
    sigma[IDX_V] = float(opts.get("motion_velocity_std_mps", 0.15))
    sigma[IDX_THETA] = np.deg2rad(float(opts.get("motion_attitude_std_deg", 2.0)))
    sigma[IDX_BG] = float(opts.get("gyro_bias_rw_std_radps_sqrt_s", 1.0e-4)) * sqrt_dt
    sigma[IDX_BA] = float(opts.get("accel_bias_rw_std_mps2_sqrt_s", 0.01)) * sqrt_dt
    sigma[[IDX_CLK_G, IDX_CLK_C]] = float(opts.get("clock_bias_rw_std_m_sqrt_s", 1.0e6)) * sqrt_dt
    return np.maximum(sigma, 1.0e-12)


def q_acc_ins_diagnostics(edge: FrozenMheEdge, options: dict | None = None) -> dict:
    """Inspect the propagated INS process covariance used by q_acc_ins mode."""
    opts = dict(options or {})
    inflation = max(float(opts.get("q_acc_ins_cov_inflation", 1.0)), 1.0e-12)
    relative_floor = max(float(opts.get("q_acc_ins_relative_eigen_floor", 1.0e-9)), 0.0)
    q = np.asarray(edge.q, dtype=float)
    if q.shape != (ERR_STATE_SIZE, ERR_STATE_SIZE) or not np.all(np.isfinite(q)):
        return {
            "valid": False,
            "reason": "invalid_shape_or_nonfinite",
            "floored_eigenvalues": INS_ERROR_STATE_SIZE,
            "condition_regularized": np.inf,
        }

    q_ins = inflation * 0.5 * (
        q[:INS_ERROR_STATE_SIZE, :INS_ERROR_STATE_SIZE]
        + q[:INS_ERROR_STATE_SIZE, :INS_ERROR_STATE_SIZE].T
    )
    inv_scale = 1.0 / _Q_ACC_INS_STATE_SCALE
    q_scaled = (inv_scale[:, None] * q_ins) * inv_scale[None, :]
    eigvals = np.linalg.eigvalsh(0.5 * (q_scaled + q_scaled.T))
    eig_max = float(np.max(eigvals)) if eigvals.size else 0.0
    if not np.isfinite(eig_max) or eig_max <= 0.0:
        return {
            "valid": False,
            "reason": "nonpositive_covariance",
            "raw_min_eigenvalue": float(np.min(eigvals)) if eigvals.size else np.nan,
            "raw_max_eigenvalue": eig_max,
            "floored_eigenvalues": INS_ERROR_STATE_SIZE,
            "condition_regularized": np.inf,
        }

    eigen_floor = max(eig_max * relative_floor, np.finfo(float).eps * eig_max)
    eigvals_reg = np.maximum(eigvals, eigen_floor)
    return {
        "valid": True,
        "reason": "ok",
        "raw_min_eigenvalue": float(np.min(eigvals)),
        "raw_max_eigenvalue": eig_max,
        "eigenvalue_floor": float(eigen_floor),
        "floored_eigenvalues": int(np.count_nonzero(eigvals < eigen_floor)),
        "condition_regularized": float(np.max(eigvals_reg) / np.min(eigvals_reg)),
    }


def _q_acc_ins_dynamics_weight(
    edge: FrozenMheEdge,
    nodes: list[FrozenMheNode],
    options: dict | None = None,
) -> np.ndarray:
    """Whiten the 15-state INS defect with Q_acc and leave clocks weak."""
    opts = dict(options or {})
    dt = 1.0
    try:
        dt = max(
            float(nodes[int(edge.to_index)].tow - nodes[int(edge.from_index)].tow),
            1.0e-3,
        )
    except Exception:
        dt = 1.0
    cache_key = (
        float(opts.get("q_acc_ins_cov_inflation", 1.0)),
        float(opts.get("q_acc_ins_relative_eigen_floor", 1.0e-9)),
        float(opts.get("clock_bias_rw_std_m_sqrt_s", 1.0e6)),
        dt,
    )
    if getattr(edge, "_q_acc_ins_weight_cache_key", None) == cache_key:
        cached = getattr(edge, "_q_acc_ins_weight_cache", None)
        if cached is not None:
            return cached

    diagnostics = q_acc_ins_diagnostics(edge, opts)
    if not diagnostics.get("valid", False):
        # A zero-IMU or corrupt edge must not inject an artificial near-hard
        # process constraint.  Keep the existing fixed model as an explicit,
        # diagnosable fallback for that edge.
        weight = np.diag(1.0 / _cpp_dynamics_sigma(edge, nodes, opts))
        edge._q_acc_ins_weight_cache_key = cache_key
        edge._q_acc_ins_weight_cache = weight
        return weight

    inflation = max(float(opts.get("q_acc_ins_cov_inflation", 1.0)), 1.0e-12)
    q = np.asarray(edge.q, dtype=float)
    q_ins = inflation * 0.5 * (
        q[:INS_ERROR_STATE_SIZE, :INS_ERROR_STATE_SIZE]
        + q[:INS_ERROR_STATE_SIZE, :INS_ERROR_STATE_SIZE].T
    )
    inv_scale = 1.0 / _Q_ACC_INS_STATE_SCALE
    q_scaled = (inv_scale[:, None] * q_ins) * inv_scale[None, :]
    eigvals, eigvecs = np.linalg.eigh(0.5 * (q_scaled + q_scaled.T))
    eigen_floor = float(diagnostics["eigenvalue_floor"])
    eigvals = np.maximum(eigvals, eigen_floor)
    w_scaled = np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    w_ins = w_scaled * inv_scale[None, :]

    weight = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE), dtype=float)
    weight[:INS_ERROR_STATE_SIZE, :INS_ERROR_STATE_SIZE] = w_ins
    fixed_sigma = _cpp_dynamics_sigma(edge, nodes, opts)
    weight[IDX_CLK_G, IDX_CLK_G] = 1.0 / fixed_sigma[IDX_CLK_G]
    weight[IDX_CLK_C, IDX_CLK_C] = 1.0 / fixed_sigma[IDX_CLK_C]
    edge._q_acc_ins_weight_cache_key = cache_key
    edge._q_acc_ins_weight_cache = weight
    return weight


def _dynamics_weight(edge: FrozenMheEdge, nodes: list[FrozenMheNode], options: dict | None = None) -> np.ndarray:
    mode = str((options or {}).get("mode", "fixed")).strip().lower()
    if mode == "q_acc_ins":
        return _q_acc_ins_dynamics_weight(edge, nodes, options)
    if mode != "fixed":
        raise ValueError(f"unsupported MHE dynamics weight mode: {mode}")
    W = np.diag(1.0 / _cpp_dynamics_sigma(edge, nodes, options))
    return W


def dynamics_residuals(
    edges: list[FrozenMheEdge],
    dx_nodes: np.ndarray,
    nodes: list[FrozenMheNode] | None = None,
    weight_options: dict | None = None,
):
    residuals = []
    raw = []
    for edge in edges:
        xi = dx_nodes[int(edge.from_index)]
        xj = dx_nodes[int(edge.to_index)]
        Phi = np.asarray(edge.phi, dtype=float).reshape(ERR_STATE_SIZE, ERR_STATE_SIZE).copy()
        r = xj - Phi @ xi
        W = _dynamics_weight(edge, nodes or [], weight_options)
        raw.append(r)
        residuals.append(W @ r)
    if not residuals:
        return np.empty(0), np.empty((0, ERR_STATE_SIZE))
    return np.concatenate(residuals), np.vstack(raw)


def doppler_between_residuals(
    nodes: list[FrozenMheNode],
    dx_nodes: np.ndarray,
    sigma_mps: float = 0.6,
    cov_scale: float = 25.0,
    max_frontend_res_norm: float = 10.0,
    min_sats: int = 4,
):
    residuals = []
    raw = []
    for i in range(len(nodes) - 1):
        meas = nodes[i + 1].measurement
        used = int(getattr(meas, "doppler_used_sats", 0) or 0)
        vel_e = getattr(meas, "doppler_velocity_ecef", None)
        if vel_e is None or used < min_sats:
            continue
        vel_e = np.asarray(vel_e, dtype=float).reshape(3)
        if not np.all(np.isfinite(vel_e)):
            continue
        dt = float(nodes[i + 1].tow - nodes[i].tow)
        if dt <= 0.0:
            continue
        W = _doppler_sqrt_information(meas, sigma_mps, cov_scale=cov_scale)
        pi = _apply_error_to_node(nodes[i], dx_nodes[i])["ecef"]
        pj = _apply_error_to_node(nodes[i + 1], dx_nodes[i + 1])["ecef"]
        r = (pj - pi) / dt - vel_e
        raw.append(r)
        residuals.append(W @ r)
    if not residuals:
        return np.empty(0), np.empty((0, 3))
    return np.concatenate(residuals), np.vstack(raw)


def doppler_direct_velocity_residuals(
    nodes: list[FrozenMheNode],
    dx_nodes: np.ndarray,
    sigma_mps: float = 0.6,
    cov_scale: float = 25.0,
    max_frontend_res_norm: float = 10.0,
    min_sats: int = 4,
):
    residuals = []
    raw = []
    for i, node in enumerate(nodes):
        meas = node.measurement
        used = int(getattr(meas, "doppler_used_sats", 0) or 0)
        vel_e = getattr(meas, "doppler_velocity_ecef", None)
        if vel_e is None or used < min_sats:
            continue
        vel_e = np.asarray(vel_e, dtype=float).reshape(3)
        if not np.all(np.isfinite(vel_e)):
            continue
        W = _doppler_sqrt_information(meas, sigma_mps, cov_scale=cov_scale)
        state = _apply_error_to_node(node, dx_nodes[i])
        vel_pred_e = Earth.cne(state["pos"]) @ state["vel"]
        r = vel_pred_e - vel_e
        raw.append(r)
        residuals.append(W @ r)
    if not residuals:
        return np.empty(0), np.empty((0, 3))
    return np.concatenate(residuals), np.vstack(raw)


def prior_residuals(nodes: list[FrozenMheNode], dx_nodes: np.ndarray, prior_std: float = 1.0e6):
    """Temporary Stage-B anchor on the first node.

    This is intentionally not the final Schur prior.  It only keeps the first
    frozen-nominal test window well posed before marginalization is added.
    """
    if not nodes:
        return np.empty(0), np.empty(0)
    cov = np.asarray(nodes[0].covariance, dtype=float).reshape(ERR_STATE_SIZE, ERR_STATE_SIZE)
    if not np.all(np.isfinite(cov)):
        cov = np.eye(ERR_STATE_SIZE) * float(prior_std) ** 2
    W = _safe_cholesky_information(cov, variance_floor=1.0e-10)
    r = dx_nodes[0]
    return W @ r, r.copy()


def information_prior_residual(
    dx_flat: np.ndarray,
    H_prior: np.ndarray,
    g_prior: np.ndarray,
    x_ref: np.ndarray | None = None,
):
    """Residual form for a linearized information prior.

    The prior cost is represented either as the raw linearized information form

        1/2 x^T H x + g^T x + const.

    or, when ``x_ref`` is provided, as the GTSAM/C++-style linear prior

        1/2 || L (x - x_ref) ||^2.

    The latter is the form produced by the reference TC-MHE marginalization:
    after Schur complement it converts ``H, g`` into a shifted reference point
    instead of carrying an explicit residual offset.
    """
    x = np.asarray(dx_flat, dtype=float).reshape(-1)
    H = 0.5 * (np.asarray(H_prior, dtype=float) + np.asarray(H_prior, dtype=float).T)
    g = np.asarray(g_prior, dtype=float).reshape(-1)
    if H.size == 0:
        return np.empty(0), np.empty(0)
    x_prefix = x[: H.shape[0]]
    if x_ref is None:
        delta = x_prefix
    else:
        delta = x_prefix - np.asarray(x_ref, dtype=float).reshape(-1)[: H.shape[0]]
    eigvals, eigvecs = np.linalg.eigh(H)
    keep = eigvals > 1.0e-12
    if not np.any(keep):
        return np.empty(0), np.empty(0)
    lam = eigvals[keep]
    V = eigvecs[:, keep]
    L = np.diag(np.sqrt(lam)) @ V.T
    d = np.zeros(lam.shape, dtype=float) if x_ref is not None else (V.T @ g) / np.sqrt(lam)
    r = L @ delta + d
    return r, delta.copy()


def _information_prior_factor(H_prior: np.ndarray, g_prior: np.ndarray, x_ref: np.ndarray | None = None):
    H = 0.5 * (np.asarray(H_prior, dtype=float) + np.asarray(H_prior, dtype=float).T)
    g = np.asarray(g_prior, dtype=float).reshape(-1)
    eigvals, eigvecs = np.linalg.eigh(H)
    keep = eigvals > 1.0e-12
    if not np.any(keep):
        return np.empty((0, H.shape[0])), np.empty(0)
    lam = eigvals[keep]
    V = eigvecs[:, keep]
    L = np.diag(np.sqrt(lam)) @ V.T
    d = np.zeros(lam.shape, dtype=float) if x_ref is not None else (V.T @ g) / np.sqrt(lam)
    return L, d


def frozen_window_residuals(
    nodes: list[FrozenMheNode],
    edges: list[FrozenMheEdge],
    dx_flat: np.ndarray | None = None,
    doppler_sigma_mps: float = 0.6,
    doppler_cov_scale: float = 25.0,
    doppler_max_res_norm: float = 10.0,
    use_doppler_direct_velocity: bool = False,
    dynamics_weight_options: dict | None = None,
    pseudorange_options: dict | None = None,
    include_first_node_prior: bool = True,
    information_prior: tuple | None = None,
):
    if dx_flat is None:
        dx_nodes = np.zeros((len(nodes), ERR_STATE_SIZE), dtype=float)
    else:
        dx_nodes = _split_dx(dx_flat, len(nodes))

    prior_parts = []
    prior_raw_parts = []
    if include_first_node_prior:
        prior_w0, prior_raw0 = prior_residuals(nodes, dx_nodes)
        prior_parts.append(prior_w0)
        prior_raw_parts.append(prior_raw0)
    if information_prior is not None:
        H_prior = information_prior[0]
        g_prior = information_prior[1]
        x_ref = information_prior[2] if len(information_prior) >= 3 else None
        prior_w1, prior_raw1 = information_prior_residual(dx_nodes.reshape(-1), H_prior, g_prior, x_ref=x_ref)
        prior_parts.append(prior_w1)
        prior_raw_parts.append(prior_raw1)
    prior_w = np.concatenate([p for p in prior_parts if p.size]) if any(p.size for p in prior_parts) else np.empty(0)
    prior_raw = np.concatenate([p for p in prior_raw_parts if p.size]) if any(p.size for p in prior_raw_parts) else np.empty(0)
    dyn_w, dyn_raw = dynamics_residuals(
        edges,
        dx_nodes,
        nodes=nodes,
        weight_options=dynamics_weight_options,
    )
    dop_w, dop_raw = doppler_between_residuals(
        nodes,
        dx_nodes,
        sigma_mps=doppler_sigma_mps,
        cov_scale=doppler_cov_scale,
        max_frontend_res_norm=doppler_max_res_norm,
    )
    if use_doppler_direct_velocity:
        dop_v_w, dop_v_raw = doppler_direct_velocity_residuals(
            nodes,
            dx_nodes,
            sigma_mps=doppler_sigma_mps,
            cov_scale=doppler_cov_scale,
            max_frontend_res_norm=doppler_max_res_norm,
        )
        if dop_v_w.size:
            dop_w = np.concatenate([dop_w, dop_v_w]) if dop_w.size else dop_v_w
            dop_raw = np.vstack([dop_raw, dop_v_raw]) if dop_raw.size else dop_v_raw
    psr_w, psr_raw = pseudorange_residuals(nodes, dx_nodes, pseudorange_options=pseudorange_options)
    # Keep the residual layout aligned with the C++ TC-MHE:
    # prior -> motion/dynamics -> doppler -> pseudorange.
    pieces = [prior_w, dyn_w, dop_w, psr_w]
    total = np.concatenate([p for p in pieces if p.size]) if any(p.size for p in pieces) else np.empty(0)
    raw = {
        "prior": prior_raw,
        "dynamics": dyn_raw,
        "doppler": dop_raw,
        "pseudorange": psr_raw,
    }
    weighted = {
        "prior": prior_w,
        "dynamics": dyn_w,
        "doppler": dop_w,
        "pseudorange": psr_w,
        "total": total,
    }
    return weighted, raw


def frozen_window_residuals_and_jacobian(
    nodes: list[FrozenMheNode],
    edges: list[FrozenMheEdge],
    dx_flat: np.ndarray,
    doppler_sigma_mps: float = 0.6,
    doppler_cov_scale: float = 25.0,
    doppler_max_res_norm: float = 10.0,
    use_doppler_direct_velocity: bool = False,
    dynamics_weight_options: dict | None = None,
    pseudorange_options: dict | None = None,
    include_first_node_prior: bool = True,
    information_prior: tuple | None = None,
):
    """Return weighted residual and an analytic/block Jacobian.

    The residual values are kept consistent with ``frozen_window_residuals``.
    Jacobians are analytic for the dominant dependencies:
    prior, dynamics, pseudorange position/clock, and Doppler between-position.
    """
    num_nodes = len(nodes)
    nvar = num_nodes * ERR_STATE_SIZE
    dx_nodes = _split_dx(dx_flat, num_nodes)
    residual_parts = []
    jac_blocks = []

    def node_cols(i: int):
        c0 = int(i) * ERR_STATE_SIZE
        return slice(c0, c0 + ERR_STATE_SIZE)

    if include_first_node_prior:
        cov = np.asarray(nodes[0].covariance, dtype=float).reshape(ERR_STATE_SIZE, ERR_STATE_SIZE)
        if not np.all(np.isfinite(cov)):
            cov = np.eye(ERR_STATE_SIZE) * 1.0e12
        W = _safe_cholesky_information(cov, variance_floor=1.0e-10)
        r = W @ dx_nodes[0]
        J = np.zeros((r.size, nvar), dtype=float)
        J[:, node_cols(0)] = W
        residual_parts.append(r)
        jac_blocks.append(J)

    if information_prior is not None:
        H_prior = information_prior[0]
        g_prior = information_prior[1]
        x_ref = information_prior[2] if len(information_prior) >= 3 else None
        L, d = _information_prior_factor(H_prior, g_prior, x_ref=x_ref)
        if L.size:
            x_prefix = dx_nodes.reshape(-1)[: L.shape[1]]
            delta = x_prefix if x_ref is None else x_prefix - np.asarray(x_ref, dtype=float).reshape(-1)[: L.shape[1]]
            r = L @ delta + d
            J = np.zeros((r.size, nvar), dtype=float)
            J[:, : L.shape[1]] = L
            residual_parts.append(r)
            jac_blocks.append(J)

    for edge in edges:
        i = int(edge.from_index)
        j = int(edge.to_index)
        Phi = np.asarray(edge.phi, dtype=float).reshape(ERR_STATE_SIZE, ERR_STATE_SIZE)
        W = _dynamics_weight(edge, nodes, dynamics_weight_options)
        raw = dx_nodes[j] - Phi @ dx_nodes[i]
        r = W @ raw
        J = np.zeros((ERR_STATE_SIZE, nvar), dtype=float)
        J[:, node_cols(i)] = -W @ Phi
        J[:, node_cols(j)] = W
        residual_parts.append(r)
        jac_blocks.append(J)

    for i in range(num_nodes - 1):
        meas = nodes[i + 1].measurement
        used = int(getattr(meas, "doppler_used_sats", 0) or 0)
        vel_e = getattr(meas, "doppler_velocity_ecef", None)
        if vel_e is None or used < 4:
            continue
        vel_e = np.asarray(vel_e, dtype=float).reshape(3)
        if not np.all(np.isfinite(vel_e)):
            continue
        dt = float(nodes[i + 1].tow - nodes[i].tow)
        if dt <= 0.0:
            continue
        W = _doppler_sqrt_information(meas, doppler_sigma_mps, cov_scale=doppler_cov_scale)
        state_i = _apply_error_to_node(nodes[i], dx_nodes[i])
        state_j = _apply_error_to_node(nodes[i + 1], dx_nodes[i + 1])
        raw = (state_j["ecef"] - state_i["ecef"]) / dt - vel_e
        r = W @ raw
        J = np.zeros((3, nvar), dtype=float)
        c_i = node_cols(i).start
        c_j = node_cols(i + 1).start
        J[:, c_i : c_i + 3] = W @ (-Earth.cne(state_i["pos"]) / dt)
        J[:, c_j : c_j + 3] = W @ (Earth.cne(state_j["pos"]) / dt)
        residual_parts.append(r)
        jac_blocks.append(J)

    if use_doppler_direct_velocity:
        for i, node in enumerate(nodes):
            meas = node.measurement
            used = int(getattr(meas, "doppler_used_sats", 0) or 0)
            vel_e = getattr(meas, "doppler_velocity_ecef", None)
            if vel_e is None or used < 4:
                continue
            vel_e = np.asarray(vel_e, dtype=float).reshape(3)
            if not np.all(np.isfinite(vel_e)):
                continue
            W = _doppler_sqrt_information(meas, doppler_sigma_mps, cov_scale=doppler_cov_scale)
            state = _apply_error_to_node(node, dx_nodes[i])
            Cne = Earth.cne(state["pos"])
            raw = Cne @ state["vel"] - vel_e
            r = W @ raw
            J = np.zeros((3, nvar), dtype=float)
            c_i = node_cols(i).start
            J[:, c_i + 3 : c_i + 6] = W @ Cne
            residual_parts.append(r)
            jac_blocks.append(J)

    for i, node in enumerate(nodes):
        state = _apply_error_to_node(node, dx_nodes[i])
        Cne = Earth.cne(state["pos"])
        opts, adaptive_opts, robust_loss, robust_f_scale = _split_pseudorange_options(pseudorange_options)
        for obs in getattr(node.measurement, "observations", []):
            base_sigma = pseudorange_sigma_cpp(obs, **opts)
            sat_xyz = np.asarray(getattr(obs, "sat_xyz", np.full(3, np.nan)), dtype=float).reshape(3)
            meas = float(getattr(obs, "pseudorange", np.nan))
            if not (np.isfinite(base_sigma) and base_sigma > 0.0 and np.all(np.isfinite(sat_xyz)) and np.isfinite(meas)):
                continue
            pred = predict_corrected_pseudorange_m(
                state["ecef"],
                obs,
                clock_gps_m=state["clock_gps"],
                clock_bds_m=state["clock_bds"],
            )
            if not np.isfinite(pred):
                continue
            diff = state["ecef"] - sat_xyz
            rho = float(np.linalg.norm(diff))
            if rho <= 1.0:
                continue
            raw = pred - meas
            sigma = adaptive_pseudorange_sigma_cpp(base_sigma, raw, **adaptive_opts)
            z = raw / sigma
            robust_scale = _robust_residual_scale(z, robust_loss, robust_f_scale)
            r = np.array([robust_scale * z], dtype=float)
            J = np.zeros((1, nvar), dtype=float)
            los_e = diff / rho
            # residual = pred - meas, pred_pos ~= los_e^T Cne dp_n.
            c0 = node_cols(i).start
            jac_scale = adaptive_pseudorange_jacobian_scale_cpp(base_sigma, raw, **adaptive_opts)
            J[0, c0 : c0 + 3] = robust_scale * (los_e @ Cne) * jac_scale
            if getattr(obs, "sys", "") in ("G", "GPS"):
                J[0, c0 + IDX_CLK_G] = robust_scale * jac_scale
            else:
                J[0, c0 + IDX_CLK_C] = robust_scale * jac_scale
            residual_parts.append(r)
            jac_blocks.append(J)

    if not residual_parts:
        return np.empty(0), np.zeros((0, nvar), dtype=float)
    return np.concatenate(residual_parts), np.vstack(jac_blocks)


def frozen_window_residuals_and_sparse_jacobian(
    nodes: list[FrozenMheNode],
    edges: list[FrozenMheEdge],
    dx_flat: np.ndarray,
    doppler_sigma_mps: float = 0.6,
    doppler_cov_scale: float = 25.0,
    doppler_max_res_norm: float = 10.0,
    use_doppler_direct_velocity: bool = False,
    dynamics_weight_options: dict | None = None,
    pseudorange_options: dict | None = None,
    include_first_node_prior: bool = True,
    information_prior: tuple | None = None,
):
    """Sparse analytic Jacobian variant for the closed-loop solver."""
    num_nodes = len(nodes)
    nvar = num_nodes * ERR_STATE_SIZE
    dx_nodes = _split_dx(dx_flat, num_nodes)

    # Count rows without constructing the full residual vector.  The previous
    # implementation called frozen_window_residuals() here only to get the
    # residual dimension, which doubled a large part of every Jacobian call.
    residual_dim = 0
    if include_first_node_prior:
        residual_dim += ERR_STATE_SIZE
    prior_L = None
    if information_prior is not None:
        x_ref = information_prior[2] if len(information_prior) >= 3 else None
        prior_L, _ = _information_prior_factor(information_prior[0], information_prior[1], x_ref=x_ref)
        if prior_L.size:
            residual_dim += prior_L.shape[0]
    residual_dim += len(edges) * ERR_STATE_SIZE

    for i in range(num_nodes - 1):
        meas = nodes[i + 1].measurement
        used = int(getattr(meas, "doppler_used_sats", 0) or 0)
        vel_e = getattr(meas, "doppler_velocity_ecef", None)
        if vel_e is None or used < 4:
            continue
        vel_e = np.asarray(vel_e, dtype=float).reshape(3)
        if not np.all(np.isfinite(vel_e)):
            continue
        dt = float(nodes[i + 1].tow - nodes[i].tow)
        if dt <= 0.0:
            continue
        residual_dim += 3

    if use_doppler_direct_velocity:
        for node in nodes:
            meas = node.measurement
            used = int(getattr(meas, "doppler_used_sats", 0) or 0)
            vel_e = getattr(meas, "doppler_velocity_ecef", None)
            if vel_e is None or used < 4:
                continue
            vel_e = np.asarray(vel_e, dtype=float).reshape(3)
            if not np.all(np.isfinite(vel_e)):
                continue
            residual_dim += 3

    opts_count, _, _, _ = _split_pseudorange_options(pseudorange_options)
    for i, node in enumerate(nodes):
        state = _apply_error_to_node(node, dx_nodes[i])
        for obs in getattr(node.measurement, "observations", []):
            sigma = pseudorange_sigma_cpp(obs, **opts_count)
            sat_xyz = np.asarray(getattr(obs, "sat_xyz", np.full(3, np.nan)), dtype=float).reshape(3)
            meas = float(getattr(obs, "pseudorange", np.nan))
            if not (np.isfinite(sigma) and sigma > 0.0 and np.all(np.isfinite(sat_xyz)) and np.isfinite(meas)):
                continue
            pred = predict_corrected_pseudorange_m(
                state["ecef"],
                obs,
                clock_gps_m=state["clock_gps"],
                clock_bds_m=state["clock_bds"],
            )
            if not np.isfinite(pred):
                continue
            diff = state["ecef"] - sat_xyz
            rho = float(np.linalg.norm(diff))
            if rho <= 1.0:
                continue
            residual_dim += 1

    J = lil_matrix((residual_dim, nvar), dtype=float)
    row = 0

    def col0(i: int) -> int:
        return int(i) * ERR_STATE_SIZE

    if include_first_node_prior:
        cov = np.asarray(nodes[0].covariance, dtype=float).reshape(ERR_STATE_SIZE, ERR_STATE_SIZE)
        if not np.all(np.isfinite(cov)):
            cov = np.eye(ERR_STATE_SIZE) * 1.0e12
        W = _safe_cholesky_information(cov, variance_floor=1.0e-10)
        J[row : row + ERR_STATE_SIZE, 0:ERR_STATE_SIZE] = W
        row += ERR_STATE_SIZE

    if information_prior is not None:
        L = prior_L
        if L.size:
            J[row : row + L.shape[0], 0 : L.shape[1]] = L
            row += L.shape[0]

    for edge in edges:
        i = int(edge.from_index)
        j = int(edge.to_index)
        Phi = np.asarray(edge.phi, dtype=float).reshape(ERR_STATE_SIZE, ERR_STATE_SIZE)
        W = _dynamics_weight(edge, nodes, dynamics_weight_options)
        J[row : row + ERR_STATE_SIZE, col0(i) : col0(i) + ERR_STATE_SIZE] = -W @ Phi
        J[row : row + ERR_STATE_SIZE, col0(j) : col0(j) + ERR_STATE_SIZE] = W
        row += ERR_STATE_SIZE

    for i in range(num_nodes - 1):
        meas = nodes[i + 1].measurement
        used = int(getattr(meas, "doppler_used_sats", 0) or 0)
        vel_e = getattr(meas, "doppler_velocity_ecef", None)
        if vel_e is None or used < 4:
            continue
        vel_e = np.asarray(vel_e, dtype=float).reshape(3)
        if not np.all(np.isfinite(vel_e)):
            continue
        dt = float(nodes[i + 1].tow - nodes[i].tow)
        if dt <= 0.0:
            continue
        W = _doppler_sqrt_information(meas, doppler_sigma_mps, cov_scale=doppler_cov_scale)
        state_i = _apply_error_to_node(nodes[i], dx_nodes[i])
        state_j = _apply_error_to_node(nodes[i + 1], dx_nodes[i + 1])
        J[row : row + 3, col0(i) : col0(i) + 3] = W @ (-Earth.cne(state_i["pos"]) / dt)
        J[row : row + 3, col0(i + 1) : col0(i + 1) + 3] = W @ (Earth.cne(state_j["pos"]) / dt)
        row += 3

    if use_doppler_direct_velocity:
        for i, node in enumerate(nodes):
            meas = node.measurement
            used = int(getattr(meas, "doppler_used_sats", 0) or 0)
            vel_e = getattr(meas, "doppler_velocity_ecef", None)
            if vel_e is None or used < 4:
                continue
            vel_e = np.asarray(vel_e, dtype=float).reshape(3)
            if not np.all(np.isfinite(vel_e)):
                continue
            W = _doppler_sqrt_information(meas, doppler_sigma_mps, cov_scale=doppler_cov_scale)
            state = _apply_error_to_node(node, dx_nodes[i])
            J[row : row + 3, col0(i) + 3 : col0(i) + 6] = W @ Earth.cne(state["pos"])
            row += 3

    for i, node in enumerate(nodes):
        state = _apply_error_to_node(node, dx_nodes[i])
        Cne = Earth.cne(state["pos"])
        c0 = col0(i)
        opts, adaptive_opts, robust_loss, robust_f_scale = _split_pseudorange_options(pseudorange_options)
        for obs in getattr(node.measurement, "observations", []):
            base_sigma = pseudorange_sigma_cpp(obs, **opts)
            sat_xyz = np.asarray(getattr(obs, "sat_xyz", np.full(3, np.nan)), dtype=float).reshape(3)
            meas = float(getattr(obs, "pseudorange", np.nan))
            if not (np.isfinite(base_sigma) and base_sigma > 0.0 and np.all(np.isfinite(sat_xyz)) and np.isfinite(meas)):
                continue
            pred = predict_corrected_pseudorange_m(
                state["ecef"],
                obs,
                clock_gps_m=state["clock_gps"],
                clock_bds_m=state["clock_bds"],
            )
            if not np.isfinite(pred):
                continue
            diff = state["ecef"] - sat_xyz
            rho = float(np.linalg.norm(diff))
            if rho <= 1.0:
                continue
            los_e = diff / rho
            raw = pred - meas
            sigma = adaptive_pseudorange_sigma_cpp(base_sigma, raw, **adaptive_opts)
            robust_scale = _robust_residual_scale(raw / sigma, robust_loss, robust_f_scale)
            jac_scale = adaptive_pseudorange_jacobian_scale_cpp(base_sigma, raw, **adaptive_opts)
            J[row, c0 : c0 + 3] = robust_scale * (los_e @ Cne) * jac_scale
            if getattr(obs, "sys", "") in ("G", "GPS"):
                J[row, c0 + IDX_CLK_G] = robust_scale * jac_scale
            else:
                J[row, c0 + IDX_CLK_C] = robust_scale * jac_scale
            row += 1

    if row != residual_dim:
        # The residual builder and Jacobian bookkeeping must stay identical.
        raise RuntimeError(f"analytic sparse Jacobian row mismatch: jac_rows={row}, residual_dim={residual_dim}")
    return np.empty(residual_dim), J.tocsr()


def residual_summary(weighted: dict, raw: dict) -> dict:
    def stats(arr):
        arr = np.asarray(arr, dtype=float).reshape(-1)
        if arr.size == 0:
            return 0, np.nan, np.nan, np.nan, np.nan
        return (
            int(arr.size),
            float(0.5 * np.dot(arr, arr)),
            float(np.sqrt(np.mean(arr * arr))),
            float(np.mean(np.abs(arr))),
            float(np.max(np.abs(arr))),
        )

    out = {}
    for name in ("prior", "dynamics", "pseudorange", "doppler", "total"):
        n, cost, rms, mean_abs, max_abs = stats(weighted.get(name, np.empty(0)))
        out[f"{name}_dim"] = n
        out[f"{name}_cost"] = cost
        out[f"{name}_rms"] = rms
        out[f"{name}_mean_abs"] = mean_abs
        out[f"{name}_max_abs"] = max_abs

    for name in ("prior", "dynamics", "pseudorange", "doppler"):
        n, cost, rms, mean_abs, max_abs = stats(raw.get(name, np.empty(0)))
        out[f"{name}_raw_dim"] = n
        out[f"{name}_raw_rms"] = rms
        out[f"{name}_raw_mean_abs"] = mean_abs
        out[f"{name}_raw_max_abs"] = max_abs
    return out


def error_state_fd_steps(num_nodes: int) -> np.ndarray:
    """Finite-difference steps matched to the 17-state units."""
    one = np.full(ERR_STATE_SIZE, 1.0e-6, dtype=float)
    one[IDX_P] = 1.0e-3
    one[IDX_V] = 1.0e-4
    one[IDX_THETA] = 1.0e-6
    one[IDX_BG] = 1.0e-8
    one[IDX_BA] = 1.0e-6
    one[IDX_CLK_G] = 1.0e-3
    one[IDX_CLK_C] = 1.0e-3
    return np.tile(one, int(num_nodes))


def finite_difference_jacobian(fun, x: np.ndarray, steps: np.ndarray | None = None):
    """Forward-difference Jacobian for staged MHE diagnostics."""
    x = np.asarray(x, dtype=float).reshape(-1)
    y0 = np.asarray(fun(x), dtype=float).reshape(-1)
    if steps is None:
        steps = np.full(x.size, 1.0e-6, dtype=float)
    else:
        steps = np.asarray(steps, dtype=float).reshape(-1)
    J = np.zeros((y0.size, x.size), dtype=float)
    for i in range(x.size):
        h = float(steps[i])
        xp = x.copy()
        xp[i] += h
        yp = np.asarray(fun(xp), dtype=float).reshape(-1)
        J[:, i] = (yp - y0) / h
    return J, y0


def schur_marginalize_first_node(J: np.ndarray, r: np.ndarray, node_dim: int = ERR_STATE_SIZE, damping: float = 1.0e-9):
    """Marginalize the first node from a linearized least-squares system.

    The linearized cost is

    1/2 ||r + J dx||^2.

    This returns the equivalent prior information on the remaining variables:

    H' = H_rr - H_rm H_mm^{-1} H_mr
    g' = g_r  - H_rm H_mm^{-1} g_m
    """
    J = np.asarray(J, dtype=float)
    r = np.asarray(r, dtype=float).reshape(-1)
    H = J.T @ J
    g = J.T @ r
    m = int(node_dim)
    H_mm = H[:m, :m]
    H_mr = H[:m, m:]
    H_rm = H[m:, :m]
    H_rr = H[m:, m:]
    g_m = g[:m]
    g_r = g[m:]

    H_mm_reg = 0.5 * (H_mm + H_mm.T) + float(damping) * np.eye(m)
    try:
        solve_Hmr = np.linalg.solve(H_mm_reg, H_mr)
        solve_gm = np.linalg.solve(H_mm_reg, g_m)
    except np.linalg.LinAlgError:
        pinv = np.linalg.pinv(H_mm_reg)
        solve_Hmr = pinv @ H_mr
        solve_gm = pinv @ g_m

    H_prior = H_rr - H_rm @ solve_Hmr
    g_prior = g_r - H_rm @ solve_gm
    H_prior = 0.5 * (H_prior + H_prior.T)
    return H_prior, g_prior, H, g


def schur_reference_from_information(
    H_prior: np.ndarray,
    g_prior: np.ndarray,
    retained_linearization: np.ndarray | None = None,
    damping: float = 1.0e-9,
) -> np.ndarray:
    """Convert Schur information ``H, g`` to a reference-point prior.

    The reference C++ TC-MHE forms the marginalized prior as

        x_ref = x_current - H^{-1} g

    and then uses ``||sqrt(H) (x - x_ref)||`` in the next window.

    Our closed-loop error-state MHE feeds the optimized retained error state
    back into the nominal nodes before the next solve, so the next variables are
    measured around zero again.  If ``retained_linearization`` is the optimized
    retained error state, the equivalent next-window reference becomes

        x_ref_next = -H^{-1} g.
    """
    H = 0.5 * (np.asarray(H_prior, dtype=float) + np.asarray(H_prior, dtype=float).T)
    g = np.asarray(g_prior, dtype=float).reshape(-1)
    if H.size == 0:
        return np.empty(0)
    H_reg = H + float(damping) * np.eye(H.shape[0])
    try:
        shift = np.linalg.solve(H_reg, g)
    except np.linalg.LinAlgError:
        shift = np.linalg.pinv(H_reg) @ g
    if retained_linearization is None:
        return -shift
    retained_linearization = np.asarray(retained_linearization, dtype=float).reshape(-1)
    return retained_linearization - shift - retained_linearization
