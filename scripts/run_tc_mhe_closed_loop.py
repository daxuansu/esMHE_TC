#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Experimental closed-loop tightly-coupled MHE.

This script leaves the frozen-nominal diagnostics intact and starts the actual
online loop:

    INS propagation -> append GNSS node -> MHE window solve -> feedback end node

It is still a staged implementation.  The current version feeds optimized
window states back to the node buffer and uses the optimized window-end state as
the initial condition for the next IMU propagation.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import deque

import numpy as np
from scipy.sparse import lil_matrix
from scipy.optimize import least_squares


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common.earth import Earth  # noqa: E402
from fileio.imufileloader import ImuFileLoader  # noqa: E402
from gnss.measurement import build_preprocessed_tc_measurements  # noqa: E402
from gnss.qc import apply_gnss_quality_control  # noqa: E402
from ins.mechanization import INSMech  # noqa: E402
from tc_ekf.error_state import (  # noqa: E402
    ERR_STATE_SIZE,
    compute_error_transition_and_noise,
    feedback_error_state,
    initial_error_covariance,
    parse_xsens_imu_noise,
)
from tc_mhe.frozen_residuals import (  # noqa: E402
    FrozenMheEdge,
    FrozenMheNode,
    frozen_window_residuals_and_sparse_jacobian,
    frozen_window_residuals,
    q_acc_ins_diagnostics,
    residual_summary,
    schur_reference_from_information,
    schur_marginalize_first_node,
)

from build_tc_mhe_frozen_nominal import _mat_stats, _rms_from_rows, _write_csv  # noqa: E402
from run_tc_kf_stage3 import (  # noqa: E402
    _apply_imu_bias,
    _apply_observable_initialization,
    _copy_imu,
    _copy_pva,
    _ecef_cov_to_ned,
    _estimate_static_imu_bias,
    _estimate_wls_initialization,
    _init_pva_from_config,
    _print_run_summary,
    _ProgressPrinter,
    _load_config,
    _load_reference,
    _nearest_reference,
    _resolve_project_path,
)


def _make_node(meas, pva, P, clock_gps, clock_bds, clock_drift_gps, clock_drift_bds, gyro_bias, acc_bias):
    return FrozenMheNode(
        tow=float(meas.tow),
        measurement=meas,
        pva=_copy_pva(pva),
        covariance=np.asarray(P, dtype=float).copy(),
        clock_gps_m=float(clock_gps),
        clock_bds_m=float(clock_bds),
        clock_drift_gps_mps=float(clock_drift_gps),
        clock_drift_bds_mps=float(clock_drift_bds),
        gyro_bias_radps=np.asarray(gyro_bias, dtype=float).reshape(3).copy(),
        acc_bias_mps2=np.asarray(acc_bias, dtype=float).reshape(3).copy(),
    )


def _estimate_epoch_dual_clock_bias(meas, pva, fallback_gps=0.0, fallback_bds=0.0, method="median"):
    """Estimate per-epoch GPS/BDS receiver clocks from current pseudoranges.

    This mirrors the C++ TC-MHE mechanism: when a new GNSS node is inserted,
    its receiver clock initial value is recomputed from that epoch's
    pseudoranges at the propagated receiver position.  The clock is not treated
    as a continuous INS state across GNSS epochs.
    """
    receiver_xyz = Earth.blh2ecef(pva.pos)
    values = {"G": [], "C": []}
    for obs in getattr(meas, "observations", []):
        sat_xyz = np.asarray(getattr(obs, "sat_xyz", np.full(3, np.nan)), dtype=float).reshape(3)
        if not np.all(np.isfinite(sat_xyz)):
            continue
        rho = float(np.linalg.norm(sat_xyz - receiver_xyz))
        pr = float(getattr(obs, "pseudorange", np.nan))
        sat_clk = float(getattr(obs, "sat_clock_bias_m", 0.0))
        if rho < 1.0 or not np.isfinite(pr + sat_clk):
            continue
        key = "G" if getattr(obs, "sys", "") in ("G", "GPS") else "C"
        values[key].append(pr + sat_clk - rho)

    def reduce(vals, fallback):
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return float(fallback)
        if method == "mean":
            return float(np.mean(arr))
        return float(np.median(arr))

    return reduce(values["G"], fallback_gps), reduce(values["C"], fallback_bds)


def _apply_dx_to_node(node: FrozenMheNode, dx: np.ndarray) -> FrozenMheNode:
    pva = _copy_pva(node.pva)
    pva, clock_gps, clock_bds, gyro_bias, acc_bias, clock_drift_gps, clock_drift_bds = feedback_error_state(
        pva,
        np.asarray(dx, dtype=float).reshape(ERR_STATE_SIZE),
        node.clock_gps_m,
        node.clock_bds_m,
        node.gyro_bias_radps,
        node.acc_bias_mps2,
        node.clock_drift_gps_mps,
        node.clock_drift_bds_mps,
    )
    return FrozenMheNode(
        tow=node.tow,
        measurement=node.measurement,
        pva=pva,
        covariance=np.asarray(node.covariance, dtype=float).copy(),
        clock_gps_m=clock_gps,
        clock_bds_m=clock_bds,
        clock_drift_gps_mps=clock_drift_gps,
        clock_drift_bds_mps=clock_drift_bds,
        gyro_bias_radps=np.asarray(gyro_bias, dtype=float).reshape(3).copy(),
        acc_bias_mps2=np.asarray(acc_bias, dtype=float).reshape(3).copy(),
    )


def _is_valid_feedback_node(node: FrozenMheNode) -> bool:
    pva = node.pva
    pos = np.asarray(pva.pos, dtype=float).reshape(3)
    vel = np.asarray(pva.vel, dtype=float).reshape(3)
    cbn = np.asarray(pva.att.cbn, dtype=float).reshape(3, 3)
    qbn = np.asarray(pva.att.qbn, dtype=float).reshape(4)
    finite_scalars = np.asarray(
        [
            node.clock_gps_m,
            node.clock_bds_m,
            node.clock_drift_gps_mps,
            node.clock_drift_bds_mps,
        ],
        dtype=float,
    )
    if not (
        np.all(np.isfinite(pos))
        and np.all(np.isfinite(vel))
        and np.all(np.isfinite(cbn))
        and np.all(np.isfinite(qbn))
        and np.all(np.isfinite(finite_scalars))
        and np.all(np.isfinite(node.gyro_bias_radps))
        and np.all(np.isfinite(node.acc_bias_mps2))
    ):
        return False
    if abs(float(pos[0])) > np.pi / 2.0 + 1e-6:
        return False
    if abs(float(pos[1])) > 2.0 * np.pi + 1e-6:
        return False
    if not (-1000.0 <= float(pos[2]) <= 20000.0):
        return False
    if float(np.linalg.norm(vel)) > 1000.0:
        return False
    if float(np.linalg.norm(qbn)) <= 1e-8:
        return False
    det = float(np.linalg.det(cbn))
    if not (0.5 <= det <= 1.5):
        return False
    return True


def _local_edges(edge_buffer: deque[FrozenMheEdge]) -> list[FrozenMheEdge]:
    return [
        FrozenMheEdge(
            from_index=i,
            to_index=i + 1,
            phi=e.phi,
            q=e.q,
            imu_steps=e.imu_steps,
        )
        for i, e in enumerate(edge_buffer)
    ]


def _solve_window(nodes, edges, information_prior, args, compute_marginal_prior: bool = True):
    timing_enabled = bool(getattr(args, "profile_timing", False))
    timing = {
        "fun_s": 0.0,
        "jac_s": 0.0,
        "least_squares_s": 0.0,
        "post_residual_s": 0.0,
        "schur_s": 0.0,
        "fun_calls": 0,
        "jac_calls": 0,
    }
    num_nodes = len(nodes)
    x0 = np.zeros(num_nodes * ERR_STATE_SIZE, dtype=float)
    if information_prior is not None and len(information_prior) >= 3:
        ref = np.asarray(information_prior[2], dtype=float).reshape(-1)
        x0[: ref.size] = ref
    use_initial_anchor = information_prior is None
    pseudorange_options = _pseudorange_options_from_args(args)
    dynamics_weight_options = _dynamics_weight_options_from_args(args)

    def fun(dx_flat):
        t0 = time.perf_counter() if timing_enabled else 0.0
        weighted, _ = frozen_window_residuals(
            nodes,
            edges,
            dx_flat=dx_flat,
            doppler_sigma_mps=args.doppler_between_sigma_mps,
            doppler_cov_scale=args.mhe_doppler_cov_scale,
            doppler_max_res_norm=args.doppler_max_res_norm,
            use_doppler_direct_velocity=args.mhe_use_doppler_direct_velocity,
            dynamics_weight_options=dynamics_weight_options,
            pseudorange_options=pseudorange_options,
            include_first_node_prior=use_initial_anchor,
            information_prior=information_prior,
        )
        if timing_enabled:
            timing["fun_s"] += time.perf_counter() - t0
            timing["fun_calls"] += 1
        return weighted["total"]

    def jac(dx_flat):
        t0 = time.perf_counter() if timing_enabled else 0.0
        _, J = frozen_window_residuals_and_sparse_jacobian(
            nodes,
            edges,
            dx_flat=dx_flat,
            doppler_sigma_mps=args.doppler_between_sigma_mps,
            doppler_cov_scale=args.mhe_doppler_cov_scale,
            doppler_max_res_norm=args.doppler_max_res_norm,
            use_doppler_direct_velocity=args.mhe_use_doppler_direct_velocity,
            dynamics_weight_options=dynamics_weight_options,
            pseudorange_options=pseudorange_options,
            include_first_node_prior=use_initial_anchor,
            information_prior=information_prior,
        )
        if timing_enabled:
            timing["jac_s"] += time.perf_counter() - t0
            timing["jac_calls"] += 1
        return J

    r0 = fun(x0)
    jac_sparsity = None
    jac_arg = jac if args.use_analytic_jac else "2-point"
    if args.use_jac_sparsity and not args.use_analytic_jac:
        jac_sparsity = _build_jac_sparsity(
            nodes,
            edges,
            r0,
            information_prior,
            use_initial_anchor,
            args,
        )
    t_ls = time.perf_counter() if timing_enabled else 0.0
    sol = least_squares(
        fun,
        x0,
        method="trf",
        jac=jac_arg,
        jac_sparsity=jac_sparsity,
        max_nfev=args.max_nfev,
        xtol=args.xtol,
        ftol=args.ftol,
        gtol=args.gtol,
        x_scale="jac",
        loss=args.loss,
        f_scale=args.loss_f_scale,
    )
    if timing_enabled:
        timing["least_squares_s"] = time.perf_counter() - t_ls
    dx_opt = np.asarray(sol.x, dtype=float).reshape(num_nodes, ERR_STATE_SIZE)
    t_post = time.perf_counter() if timing_enabled else 0.0
    weighted, raw = frozen_window_residuals(
        nodes,
        edges,
        dx_flat=dx_opt.reshape(-1),
        doppler_sigma_mps=args.doppler_between_sigma_mps,
        doppler_cov_scale=args.mhe_doppler_cov_scale,
        doppler_max_res_norm=args.doppler_max_res_norm,
        use_doppler_direct_velocity=args.mhe_use_doppler_direct_velocity,
        dynamics_weight_options=dynamics_weight_options,
        pseudorange_options=pseudorange_options,
        include_first_node_prior=use_initial_anchor,
        information_prior=information_prior,
    )
    vals = residual_summary(weighted, raw)
    if timing_enabled:
        timing["post_residual_s"] = time.perf_counter() - t_post

    new_prior = None
    if compute_marginal_prior and num_nodes > 1:
        # Reuse SciPy's final Jacobian/residual instead of recomputing a full
        # finite-difference Jacobian for Schur.  This preserves the same
        # linearized least-squares system while removing duplicate computation.
        t_schur = time.perf_counter() if timing_enabled else 0.0
        J = sol.jac.toarray() if hasattr(sol.jac, "toarray") else np.asarray(sol.jac, dtype=float)
        r_lin = np.asarray(sol.fun, dtype=float).reshape(-1)
        H_prior, g_prior, _, _ = schur_marginalize_first_node(
            J,
            r_lin,
            node_dim=ERR_STATE_SIZE,
            damping=args.schur_damping,
        )
        retained_dx = dx_opt[1:].reshape(-1)
        x_ref = schur_reference_from_information(
            H_prior,
            g_prior,
            retained_linearization=retained_dx,
            damping=args.schur_damping,
        )
        if timing_enabled:
            timing["schur_s"] = time.perf_counter() - t_schur
        new_prior = (H_prior, g_prior, x_ref)
    return {
        "dx": dx_opt,
        "cost_before": 0.5 * float(np.dot(r0, r0)),
        "cost_after": float(sol.cost),
        "nfev": int(sol.nfev),
        "status": int(sol.status),
        "message": str(sol.message).replace("\n", " "),
        "summary": vals,
        "prior": new_prior,
        "timing": timing,
    }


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
        "robust_loss": str(args.pr_robust_loss),
        "robust_f_scale": float(args.pr_robust_f_scale),
    }


def _dynamics_weight_options_from_args(args) -> dict:
    return {
        "mode": str(args.mhe_dynamics_weight_mode),
        "motion_position_std_m": float(args.mhe_motion_position_std_m),
        "motion_velocity_std_mps": float(args.mhe_motion_velocity_std_mps),
        "motion_attitude_std_deg": float(args.mhe_motion_attitude_std_deg),
        "gyro_bias_rw_std_radps_sqrt_s": float(args.mhe_gyro_bias_rw_std_radps_sqrt_s),
        "accel_bias_rw_std_mps2_sqrt_s": float(args.mhe_accel_bias_rw_std_mps2_sqrt_s),
        "clock_bias_rw_std_m_sqrt_s": float(args.mhe_clock_bias_rw_std_m_sqrt_s),
        "clock_drift_rw_std_mps_sqrt_s": float(args.mhe_clock_drift_rw_std_mps_sqrt_s),
        "q_acc_ins_cov_inflation": float(args.mhe_q_acc_ins_cov_inflation),
        "q_acc_ins_relative_eigen_floor": float(args.mhe_q_acc_ins_relative_eigen_floor),
    }


def _validate_mhe_solution(result: dict, args) -> None:
    """Reject numerically catastrophic windows before they can corrupt feedback."""
    dx = np.asarray(result["dx"], dtype=float)
    vals = result.get("summary", {})

    def check_limit(name: str, value: float, limit: float, unit: str) -> None:
        if limit > 0.0 and np.isfinite(value) and value > limit:
            raise ValueError(f"MHE solution rejected: {name}={value:.6g}{unit} > {limit:.6g}{unit}")

    max_pos = float(np.max(np.linalg.norm(dx[:, 0:3], axis=1))) if dx.size else 0.0
    max_vel = float(np.max(np.linalg.norm(dx[:, 3:6], axis=1))) if dx.size else 0.0
    max_att_deg = float(np.degrees(np.max(np.linalg.norm(dx[:, 6:9], axis=1)))) if dx.size else 0.0
    psr_raw_rms = float(vals.get("pseudorange_raw_rms", np.nan))

    check_limit("max_node_dx_pos", max_pos, float(args.mhe_max_node_dx_pos_m), "m")
    check_limit("max_node_dx_vel", max_vel, float(args.mhe_max_node_dx_vel_mps), "m/s")
    check_limit("max_node_dx_att", max_att_deg, float(args.mhe_max_node_dx_att_deg), "deg")
    check_limit("pseudorange_raw_rms", psr_raw_rms, float(args.mhe_max_pseudorange_raw_rms_m), "m")


def _factor_layout_rows(window_index: int, end_node: int, tow: float, vals: dict) -> list[dict]:
    """Return C++ TC-MHE residual-layout diagnostics for one optimized window.

    The order intentionally matches the reference TC-MHE residual vector:
    prior -> motion/dynamics -> doppler -> pseudorange.
    """
    total_cost = float(vals.get("total_cost", np.nan))
    rows = []
    for order, factor in enumerate(("prior", "dynamics", "doppler", "pseudorange")):
        cost = float(vals.get(f"{factor}_cost", np.nan))
        share = cost / total_cost * 100.0 if np.isfinite(cost) and np.isfinite(total_cost) and total_cost > 0.0 else np.nan
        rows.append(
            {
                "window_index": window_index,
                "end_node": end_node,
                "tow": f"{tow:.3f}",
                "layout_order": order,
                "factor": factor,
                "weighted_dim": int(vals.get(f"{factor}_dim", 0) or 0),
                "weighted_cost": "nan" if not np.isfinite(cost) else f"{cost:.9e}",
                "cost_share_pct": "nan" if not np.isfinite(share) else f"{share:.6f}",
                "weighted_rms": f"{float(vals.get(f'{factor}_rms', np.nan)):.9e}",
                "weighted_mean_abs": f"{float(vals.get(f'{factor}_mean_abs', np.nan)):.9e}",
                "weighted_max_abs": f"{float(vals.get(f'{factor}_max_abs', np.nan)):.9e}",
                "raw_dim": int(vals.get(f"{factor}_raw_dim", 0) or 0),
                "raw_rms": f"{float(vals.get(f'{factor}_raw_rms', np.nan)):.9e}",
                "raw_mean_abs": f"{float(vals.get(f'{factor}_raw_mean_abs', np.nan)):.9e}",
                "raw_max_abs": f"{float(vals.get(f'{factor}_raw_max_abs', np.nan)):.9e}",
            }
        )
    return rows


def _factor_layout_averages(layout_rows: list[dict]) -> list[str]:
    lines = ["", "[RESIDUAL_LAYOUT_AVG]", "layout_order=prior,dynamics,doppler,pseudorange"]
    for factor in ("prior", "dynamics", "doppler", "pseudorange"):
        rows = [r for r in layout_rows if r.get("factor") == factor]
        if not rows:
            lines.append(f"{factor}=no_rows")
            continue
        def vals(key):
            out = []
            for r in rows:
                try:
                    v = float(r.get(key, "nan"))
                except (TypeError, ValueError):
                    v = np.nan
                if np.isfinite(v):
                    out.append(v)
            return np.asarray(out, dtype=float)
        dim = vals("weighted_dim")
        cost = vals("weighted_cost")
        share = vals("cost_share_pct")
        wrms = vals("weighted_rms")
        rrms = vals("raw_rms")
        lines.append(
            f"{factor}: avg_dim={np.mean(dim):.3f}, avg_cost={np.mean(cost):.9e}, "
            f"avg_share_pct={np.mean(share):.6f}, avg_weighted_rms={np.mean(wrms):.9e}, "
            f"avg_raw_rms={np.mean(rrms):.9e}"
        )
    return lines


def _valid_doppler(meas, max_frontend_res_norm: float, min_sats: int = 4) -> bool:
    vel_e = getattr(meas, "doppler_velocity_ecef", None)
    used = int(getattr(meas, "doppler_used_sats", 0) or 0)
    if vel_e is None or used < min_sats:
        return False
    return bool(np.all(np.isfinite(np.asarray(vel_e, dtype=float).reshape(3))))


def _valid_pseudorange_obs(obs) -> bool:
    pr = float(getattr(obs, "pseudorange", np.nan))
    sat_xyz = np.asarray(getattr(obs, "sat_xyz", np.full(3, np.nan)), dtype=float).reshape(3)
    return bool(np.isfinite(pr) and np.all(np.isfinite(sat_xyz)))


def _mark_node_block(S, row_start: int, row_count: int, node_index: int):
    if row_count <= 0:
        return
    col0 = int(node_index) * ERR_STATE_SIZE
    S[row_start : row_start + row_count, col0 : col0 + ERR_STATE_SIZE] = True


def _build_jac_sparsity(nodes, edges, r0, information_prior, use_initial_anchor: bool, args):
    """Conservative block sparsity for TC-MHE finite-difference Jacobian.

    Residual order must match frozen_window_residuals:
    prior, dynamics, doppler, pseudorange.
    """
    num_nodes = len(nodes)
    nvar = num_nodes * ERR_STATE_SIZE
    nres = int(np.asarray(r0).size)
    S = lil_matrix((nres, nvar), dtype=bool)
    row = 0

    if use_initial_anchor:
        _mark_node_block(S, row, ERR_STATE_SIZE, 0)
        row += ERR_STATE_SIZE
    elif information_prior is not None:
        H_prior = np.asarray(information_prior[0], dtype=float)
        eigvals = np.linalg.eigvalsh(0.5 * (H_prior + H_prior.T))
        prior_rows = int(np.sum(eigvals > 1.0e-12))
        prior_cols = min(int(H_prior.shape[0]), nvar)
        if prior_rows > 0 and prior_cols > 0:
            S[row : row + prior_rows, 0:prior_cols] = True
        row += prior_rows

    for edge in edges:
        _mark_node_block(S, row, ERR_STATE_SIZE, int(edge.from_index))
        _mark_node_block(S, row, ERR_STATE_SIZE, int(edge.to_index))
        row += ERR_STATE_SIZE

    for i in range(num_nodes - 1):
        if _valid_doppler(nodes[i + 1].measurement, args.doppler_max_res_norm):
            _mark_node_block(S, row, 3, i)
            _mark_node_block(S, row, 3, i + 1)
            row += 3

    if args.mhe_use_doppler_direct_velocity:
        for i, node in enumerate(nodes):
            if _valid_doppler(node.measurement, args.doppler_max_res_norm):
                _mark_node_block(S, row, 3, i)
                row += 3

    for i, node in enumerate(nodes):
        obs_count = sum(1 for obs in getattr(node.measurement, "observations", []) if _valid_pseudorange_obs(obs))
        _mark_node_block(S, row, obs_count, i)
        row += obs_count

    if row != nres:
        # Fall back to dense if bookkeeping ever drifts from the residual builder.
        dense = lil_matrix((nres, nvar), dtype=bool)
        dense[:, :] = True
        return dense.tocsr()
    return S.tocsr()


def _nav_row(win_idx, end_global_idx, node, ref_rows, max_ref_dt):
    ref, ref_dt = _nearest_reference(ref_rows, node.tow, max_ref_dt) if ref_rows else (None, np.nan)
    if ref is not None:
        err = Earth.global2local(ref["blh"], node.pva.pos)
        ref_vel = np.asarray(ref.get("vel_ned", np.full(3, np.nan)), dtype=float).reshape(3)
        vel_err = np.asarray(node.pva.vel, dtype=float).reshape(3) - ref_vel
    else:
        err = np.full(3, np.nan)
        vel_err = np.full(3, np.nan)
    return {
        "window_index": win_idx,
        "end_node": end_global_idx,
        "tow": f"{node.tow:.3f}",
        "ref_dt_s": "nan" if not np.isfinite(ref_dt) else f"{ref_dt:.6f}",
        "lat_deg": f"{np.degrees(node.pva.pos[0]):.12f}",
        "lon_deg": f"{np.degrees(node.pva.pos[1]):.12f}",
        "height_m": f"{node.pva.pos[2]:.6f}",
        "vel_n_mps": f"{node.pva.vel[0]:.6f}",
        "vel_e_mps": f"{node.pva.vel[1]:.6f}",
        "vel_d_mps": f"{node.pva.vel[2]:.6f}",
        "roll_deg": f"{np.degrees(node.pva.att.euler[0]):.6f}",
        "pitch_deg": f"{np.degrees(node.pva.att.euler[1]):.6f}",
        "yaw_deg": f"{np.degrees(node.pva.att.euler[2]):.6f}",
        "err_n_m": "nan" if not np.isfinite(err[0]) else f"{err[0]:.6f}",
        "err_e_m": "nan" if not np.isfinite(err[1]) else f"{err[1]:.6f}",
        "err_d_m": "nan" if not np.isfinite(err[2]) else f"{err[2]:.6f}",
        "err_h_m": "nan" if not np.all(np.isfinite(err[:2])) else f"{np.linalg.norm(err[:2]):.6f}",
        "err_3d_m": "nan" if not np.all(np.isfinite(err)) else f"{np.linalg.norm(err):.6f}",
        "vel_err_h_mps": "nan" if not np.all(np.isfinite(vel_err[:2])) else f"{np.linalg.norm(vel_err[:2]):.6f}",
        "vel_err_3d_mps": "nan" if not np.all(np.isfinite(vel_err)) else f"{np.linalg.norm(vel_err):.6f}",
        "clock_gps_m": f"{node.clock_gps_m:.6f}",
        "clock_bds_m": f"{node.clock_bds_m:.6f}",
        "clock_drift_gps_mps": f"{node.clock_drift_gps_mps:.6f}",
        "clock_drift_bds_mps": f"{node.clock_drift_bds_mps:.6f}",
    }


def run_closed_loop(args):
    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    process_cfg = cfg.get("process", {})
    gnss_cfg = cfg.get("gnss", {})

    imu_path = _resolve_project_path(args.imu or data_cfg["imu_path"])
    gnss_raw_path = _resolve_project_path(args.gnss_raw or data_cfg["gnss_raw_path"])
    doppler_path = _resolve_project_path(args.doppler or data_cfg.get("doppler_path", ""))
    truth_path = _resolve_project_path(args.truth or data_cfg.get("truth_path", ""))
    out_dir = _resolve_project_path(args.out_dir or os.path.join(data_cfg.get("output_dir", "./outputs"), "tc_mhe_closed_loop"))
    systems = tuple(args.systems or gnss_cfg.get("systems", ("G", "C")))

    measurements = build_preprocessed_tc_measurements(
        gnss_raw_path,
        doppler_path=doppler_path if os.path.exists(doppler_path) else None,
        systems=systems,
    )
    if not measurements:
        raise RuntimeError(f"No GNSS measurements loaded from {gnss_raw_path}")
    ref_rows = _load_reference(truth_path) if truth_path and os.path.exists(truth_path) else []

    start_tow = float(process_cfg.get("start_time", measurements[0].tow)) if args.start_tow is None else args.start_tow
    end_cfg = float(process_cfg.get("end_time", -1))
    end_tow = measurements[-1].tow if end_cfg < 0 else end_cfg
    if args.end_tow is not None:
        end_tow = args.end_tow
    meas_seq = [m for m in measurements if start_tow <= m.tow <= end_tow]
    if args.max_epochs is not None:
        meas_seq = meas_seq[: max(0, int(args.max_epochs))]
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
    if not meas_seq:
        raise RuntimeError("No GNSS epochs selected for MHE")

    imu_loader = ImuFileLoader(imu_path, columns=9, rate=int(process_cfg.get("imu_rate_hz", 100)))
    imupre = imu_loader.next()
    imucur = imu_loader.next()
    if imupre is None or imucur is None:
        raise RuntimeError(f"No usable IMU data from {imu_path}")

    pva = _init_pva_from_config(cfg)
    gyro_bias = np.zeros(3, dtype=float)
    acc_bias = np.zeros(3, dtype=float)
    if args.estimate_static_imu_bias:
        gyro_bias, acc_bias, _ = _estimate_static_imu_bias(imu_path, pva, args.static_bias_duration_s)

    clock_gps = 0.0
    clock_bds = 0.0
    clock_drift_gps = 0.0
    clock_drift_bds = 0.0
    wls_init = None
    if bool(gnss_cfg.get("init_from_wls", True)):
        wls_init = _estimate_wls_initialization(meas_seq, Earth.blh2ecef(pva.pos))
        if wls_init is not None:
            pva.pos = Earth.ecef2blh(wls_init["xyz"])
            clock_gps = wls_init["clock_gps_m"]
            clock_bds = wls_init["clock_bds_m"]
    cfg_for_cov, observable_init = _apply_observable_initialization(
        cfg,
        pva,
        meas_seq,
        imu_path,
        process_cfg,
        args,
    )

    position_cov_ned = _ecef_cov_to_ned(pva.pos, wls_init["cov_xyz"]) if wls_init is not None else None
    P = initial_error_covariance(
        cfg_for_cov,
        wls_init["clock_std_gps_m"] if wls_init is not None else args.initial_clock_std_m,
        wls_init["clock_std_bds_m"] if wls_init is not None else args.initial_clock_std_m,
        wls_init["clock_drift_std_gps_mps"] if wls_init is not None else args.initial_clock_drift_std_mps,
        wls_init["clock_drift_std_bds_mps"] if wls_init is not None else args.initial_clock_drift_std_mps,
        position_cov_ned=position_cov_ned,
    )
    imu_noise = parse_xsens_imu_noise(_resolve_project_path(data_cfg["imu_param_path"]))
    if wls_init is not None:
        imu_noise.clock_bias_rw[:] = [wls_init["clock_bias_rw_gps_m_sqrt_s"], wls_init["clock_bias_rw_bds_m_sqrt_s"]]
        imu_noise.clock_drift_rw[:] = [
            wls_init["clock_drift_rw_gps_mps_sqrt_s"],
            wls_init["clock_drift_rw_bds_mps_sqrt_s"],
        ]
    else:
        imu_noise.clock_bias_rw[:] = args.clock_bias_rw_m_sqrt_s
        imu_noise.clock_drift_rw[:] = args.clock_drift_rw_mps_sqrt_s

    node_buffer: deque[FrozenMheNode] = deque()
    edge_buffer: deque[FrozenMheEdge] = deque()
    information_prior = None
    Phi_acc = np.eye(ERR_STATE_SIZE)
    Q_acc = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE), dtype=float)
    edge_imu_steps = 0
    propagated_imu = 0
    solved_windows = 0
    failed_windows = 0
    prior_reset_on_failure_count = 0
    epoch_clock_reinit_count = 0
    last_clock_reinit_info = None
    q_acc_ins_edge_count = 0
    q_acc_ins_fallback_edge_count = 0
    q_acc_ins_floored_eigenvalue_count = 0
    q_acc_ins_condition_sum = 0.0
    q_acc_ins_condition_max = 0.0
    nav_rows = []
    diag_rows = []
    layout_rows = []
    timing_totals = {
        "propagation_s": 0.0,
        "solve_total_s": 0.0,
        "least_squares_s": 0.0,
        "fun_s": 0.0,
        "jac_s": 0.0,
        "post_residual_s": 0.0,
        "schur_s": 0.0,
        "feedback_s": 0.0,
        "summary_s": 0.0,
        "fun_calls": 0,
        "jac_calls": 0,
    }

    max_window_size = max(1, int(args.window_size))
    progress = _ProgressPrinter("TC_MHE_CLOSED_LOOP", len(meas_seq), enabled=not bool(args.no_progress))
    progress.update(0)
    for meas_idx, meas in enumerate(meas_seq):
        progress.update(meas_idx)
        t_prop = time.perf_counter() if args.profile_timing else 0.0
        while imucur is not None and imucur.time <= meas.tow + args.imu_time_tolerance:
            if imucur.time >= start_tow - args.imu_time_tolerance:
                imupre_corr = _apply_imu_bias(_copy_imu(imupre), gyro_bias, acc_bias)
                imucur_corr = _apply_imu_bias(_copy_imu(imucur), gyro_bias, acc_bias)
                Phi_step, Q_step = compute_error_transition_and_noise(pva, imucur_corr, imu_noise)
                Phi_acc = Phi_step @ Phi_acc
                Q_acc = Phi_step @ Q_acc @ Phi_step.T + Q_step
                Q_acc = 0.5 * (Q_acc + Q_acc.T)
                P = Phi_step @ P @ Phi_step.T + Q_step
                P = 0.5 * (P + P.T)
                pva = INSMech.insMech(pva, imupre_corr, imucur_corr)
                clock_gps += clock_drift_gps * imucur_corr.dt
                clock_bds += clock_drift_bds * imucur_corr.dt
                propagated_imu += 1
                edge_imu_steps += 1
            imupre = imucur
            imucur = imu_loader.next()
        if args.profile_timing:
            timing_totals["propagation_s"] += time.perf_counter() - t_prop

        prev_clock_gps = float(clock_gps)
        prev_clock_bds = float(clock_bds)
        clock_gps, clock_bds = _estimate_epoch_dual_clock_bias(
            meas,
            pva,
            fallback_gps=clock_gps,
            fallback_bds=clock_bds,
            method="median",
        )
        clock_drift_gps = 0.0
        clock_drift_bds = 0.0
        epoch_clock_reinit_count += 1
        last_clock_reinit_info = {
            "clock_gps_m": float(clock_gps),
            "clock_bds_m": float(clock_bds),
            "jump_gps_m": float(clock_gps - prev_clock_gps),
            "jump_bds_m": float(clock_bds - prev_clock_bds),
        }

        if node_buffer:
            if str(args.mhe_dynamics_weight_mode).lower() == "q_acc_ins":
                q_diag = q_acc_ins_diagnostics(
                    FrozenMheEdge(
                        from_index=len(node_buffer) - 1,
                        to_index=len(node_buffer),
                        phi=Phi_acc,
                        q=Q_acc,
                        imu_steps=edge_imu_steps,
                    ),
                    _dynamics_weight_options_from_args(args),
                )
                q_acc_ins_edge_count += 1
                if not q_diag.get("valid", False):
                    q_acc_ins_fallback_edge_count += 1
                else:
                    q_acc_ins_floored_eigenvalue_count += int(q_diag.get("floored_eigenvalues", 0))
                    q_cond = float(q_diag.get("condition_regularized", np.nan))
                    if np.isfinite(q_cond):
                        q_acc_ins_condition_sum += q_cond
                        q_acc_ins_condition_max = max(q_acc_ins_condition_max, q_cond)
            edge_buffer.append(
                FrozenMheEdge(
                    from_index=len(node_buffer) - 1,
                    to_index=len(node_buffer),
                    phi=Phi_acc.copy(),
                    q=Q_acc.copy(),
                    imu_steps=edge_imu_steps,
                )
            )
        node_buffer.append(
            _make_node(meas, pva, P, clock_gps, clock_bds, clock_drift_gps, clock_drift_bds, gyro_bias, acc_bias)
        )
        Phi_acc = np.eye(ERR_STATE_SIZE)
        Q_acc = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE), dtype=float)
        edge_imu_steps = 0

        need_marginalize = len(node_buffer) > max_window_size
        local_nodes = list(node_buffer)
        local_edges = _local_edges(edge_buffer)
        try:
            t_solve_total = time.perf_counter() if args.profile_timing else 0.0
            result = _solve_window(
                local_nodes,
                local_edges,
                information_prior,
                args,
                compute_marginal_prior=need_marginalize,
            )
            if args.profile_timing:
                timing_totals["solve_total_s"] += time.perf_counter() - t_solve_total
                for key, value in result.get("timing", {}).items():
                    if key in timing_totals:
                        timing_totals[key] += value
            if args.mhe_enable_solution_rejection:
                _validate_mhe_solution(result, args)
            dx = result["dx"]
            t_feedback = time.perf_counter() if args.profile_timing else 0.0
            corrected_nodes = [_apply_dx_to_node(n, d) for n, d in zip(local_nodes, dx)]
            invalid = [idx for idx, node in enumerate(corrected_nodes) if not _is_valid_feedback_node(node)]
            if invalid:
                raise ValueError(f"invalid MHE feedback node(s): {invalid}")
            node_buffer = deque(corrected_nodes)
            if need_marginalize:
                information_prior = result["prior"]
                if information_prior is None:
                    raise ValueError("marginal prior was not produced for an overfull MHE window")
                node_buffer.popleft()
                edge_buffer.popleft()
            pva = _copy_pva(corrected_nodes[-1].pva)
            clock_gps = corrected_nodes[-1].clock_gps_m
            clock_bds = corrected_nodes[-1].clock_bds_m
            clock_drift_gps = corrected_nodes[-1].clock_drift_gps_mps
            clock_drift_bds = corrected_nodes[-1].clock_drift_bds_mps
            gyro_bias = corrected_nodes[-1].gyro_bias_radps.copy()
            acc_bias = corrected_nodes[-1].acc_bias_mps2.copy()
            if args.profile_timing:
                timing_totals["feedback_s"] += time.perf_counter() - t_feedback
            solved_windows += 1
            win_idx = solved_windows - 1
            t_summary = time.perf_counter() if args.profile_timing else 0.0
            vals = result["summary"]
            H_stats = _mat_stats(information_prior[0]) if information_prior is not None else {"cond": np.nan}
            layout_rows.extend(_factor_layout_rows(win_idx, meas_idx, meas.tow, vals))
            diag_rows.append(
                {
                    "window_index": win_idx,
                    "end_node": meas_idx,
                    "tow": f"{meas.tow:.3f}",
                    "cost_before": f"{result['cost_before']:.9e}",
                    "cost_after": f"{result['cost_after']:.9e}",
                    "cost_drop_pct": f"{(result['cost_before'] - result['cost_after']) / result['cost_before'] * 100.0:.6f}" if result["cost_before"] > 0 else "nan",
                    "nfev": result["nfev"],
                    "status": result["status"],
                    "after_total_rms": f"{vals.get('total_rms', np.nan):.9e}",
                    "after_prior_dim": vals.get("prior_dim", 0),
                    "after_dynamics_dim": vals.get("dynamics_dim", 0),
                    "after_doppler_dim": vals.get("doppler_dim", 0),
                    "after_pseudorange_dim": vals.get("pseudorange_dim", 0),
                    "after_prior_cost": f"{vals.get('prior_cost', np.nan):.9e}",
                    "after_dynamics_cost": f"{vals.get('dynamics_cost', np.nan):.9e}",
                    "after_doppler_cost": f"{vals.get('doppler_cost', np.nan):.9e}",
                    "after_pseudorange_cost": f"{vals.get('pseudorange_cost', np.nan):.9e}",
                    "after_pseudorange_raw_rms": f"{vals.get('pseudorange_raw_rms', np.nan):.9e}",
                    "after_doppler_raw_rms": f"{vals.get('doppler_raw_rms', np.nan):.9e}",
                    "dx_end_pos_norm_m": f"{np.linalg.norm(dx[-1, 0:3]):.9e}",
                    "dx_end_vel_norm_mps": f"{np.linalg.norm(dx[-1, 3:6]):.9e}",
                    "dx_end_clock_abs_max_m": f"{np.max(np.abs(dx[-1, [15, 16]])):.9e}",
                    "prior_out_H_cond_pos": f"{H_stats['cond']:.9e}",
                    "epoch_clock_gps_m": f"{float(last_clock_reinit_info.get('clock_gps_m', np.nan)):.9e}" if last_clock_reinit_info else "nan",
                    "epoch_clock_bds_m": f"{float(last_clock_reinit_info.get('clock_bds_m', np.nan)):.9e}" if last_clock_reinit_info else "nan",
                    "epoch_clock_jump_gps_m": f"{float(last_clock_reinit_info.get('jump_gps_m', np.nan)):.9e}" if last_clock_reinit_info else "nan",
                    "epoch_clock_jump_bds_m": f"{float(last_clock_reinit_info.get('jump_bds_m', np.nan)):.9e}" if last_clock_reinit_info else "nan",
                    "message": result["message"],
                    "timing_solve_total_s": f"{result.get('timing', {}).get('least_squares_s', np.nan):.9e}",
                    "timing_fun_s": f"{result.get('timing', {}).get('fun_s', np.nan):.9e}",
                    "timing_jac_s": f"{result.get('timing', {}).get('jac_s', np.nan):.9e}",
                    "timing_post_residual_s": f"{result.get('timing', {}).get('post_residual_s', np.nan):.9e}",
                    "timing_schur_s": f"{result.get('timing', {}).get('schur_s', np.nan):.9e}",
                    "timing_fun_calls": result.get("timing", {}).get("fun_calls", 0),
                    "timing_jac_calls": result.get("timing", {}).get("jac_calls", 0),
                }
            )
            nav_rows.append(_nav_row(win_idx, meas_idx, node_buffer[-1], ref_rows, args.max_ref_dt))
            if args.profile_timing:
                timing_totals["summary_s"] += time.perf_counter() - t_summary
        except Exception as exc:
            failed_windows += 1
            if len(node_buffer) > max_window_size:
                node_buffer.popleft()
                if edge_buffer:
                    edge_buffer.popleft()
            if args.reset_prior_on_failure:
                information_prior = None
                prior_reset_on_failure_count += 1
            diag_rows.append(
                {
                    "window_index": solved_windows + failed_windows - 1,
                    "end_node": meas_idx,
                    "tow": f"{meas.tow:.3f}",
                    "cost_before": "nan",
                    "cost_after": "nan",
                    "cost_drop_pct": "nan",
                    "nfev": 0,
                    "status": -999,
                    "after_total_rms": "nan",
                    "after_prior_dim": 0,
                    "after_dynamics_dim": 0,
                    "after_doppler_dim": 0,
                    "after_pseudorange_dim": 0,
                    "after_prior_cost": "nan",
                    "after_dynamics_cost": "nan",
                    "after_doppler_cost": "nan",
                    "after_pseudorange_cost": "nan",
                    "after_pseudorange_raw_rms": "nan",
                    "after_doppler_raw_rms": "nan",
                    "dx_end_pos_norm_m": "nan",
                    "dx_end_vel_norm_mps": "nan",
                    "dx_end_clock_abs_max_m": "nan",
                    "prior_out_H_cond_pos": "nan",
                    "epoch_clock_gps_m": f"{float(last_clock_reinit_info.get('clock_gps_m', np.nan)):.9e}" if last_clock_reinit_info else "nan",
                    "epoch_clock_bds_m": f"{float(last_clock_reinit_info.get('clock_bds_m', np.nan)):.9e}" if last_clock_reinit_info else "nan",
                    "epoch_clock_jump_gps_m": f"{float(last_clock_reinit_info.get('jump_gps_m', np.nan)):.9e}" if last_clock_reinit_info else "nan",
                    "epoch_clock_jump_bds_m": f"{float(last_clock_reinit_info.get('jump_bds_m', np.nan)):.9e}" if last_clock_reinit_info else "nan",
                    "message": repr(exc),
                    "timing_solve_total_s": "nan",
                    "timing_fun_s": "nan",
                    "timing_jac_s": "nan",
                    "timing_post_residual_s": "nan",
                    "timing_schur_s": "nan",
                    "timing_fun_calls": 0,
                    "timing_jac_calls": 0,
                }
            )
    progress.finish()

    nav_path = os.path.join(out_dir, "tc_mhe_closed_loop_nav.csv")
    diag_path = os.path.join(out_dir, "tc_mhe_closed_loop_diagnostics.csv")
    layout_path = os.path.join(out_dir, "tc_mhe_residual_layout.csv")
    summary_path = os.path.join(out_dir, "tc_mhe_closed_loop_summary.txt")
    _write_csv(nav_path, nav_rows)
    _write_csv(diag_path, diag_rows)
    _write_csv(layout_path, layout_rows)
    lines = [
        "[TC_MHE_CLOSED_LOOP]",
        "status=cpp_aligned_closed_loop_feedback_enabled",
        "loop=INS propagation -> append GNSS node -> optimize growing/sliding window -> feedback latest node -> marginalize only when over window",
        "output_policy=write_window_latest_node_for_every_gnss_epoch",
        f"window_size={args.window_size}",
        f"start_tow={start_tow:.3f}",
        f"end_tow={end_tow:.3f}",
        f"gnss_epochs_requested={len(meas_seq)}",
        f"imu_steps_propagated={propagated_imu}",
        f"solved_windows={solved_windows}",
        f"failed_windows={failed_windows}",
        f"solution_rejection_enabled={args.mhe_enable_solution_rejection}",
        f"prior_reset_on_failure_enabled={args.reset_prior_on_failure}",
        f"prior_reset_on_failure_count={prior_reset_on_failure_count}",
        "clock_initialization=per_epoch_pseudorange_median",
        f"epoch_clock_reinit_count={epoch_clock_reinit_count}",
        f"gnss_qc_enabled={qc_stats.get('enabled', False)}",
        f"gnss_qc_min_elevation_deg={args.gnss_min_elevation_deg:.3f}",
        f"gnss_qc_postfit_reject_m={args.gnss_postfit_reject_m:.3f}",
        f"gnss_qc_raw_obs={qc_stats.get('raw', 0)}",
        f"gnss_qc_kept_obs={qc_stats.get('kept', 0)}",
        f"gnss_qc_removed_obs={qc_stats.get('removed', 0)}",
        f"gnss_qc_elevation_removed={qc_stats.get('elevation_removed', 0)}",
        f"gnss_qc_residual_removed={qc_stats.get('residual_removed', 0)}",
        f"max_nfev={args.max_nfev}",
        f"least_squares_loss={args.loss}",
        f"least_squares_loss_f_scale={args.loss_f_scale}",
        f"use_analytic_jac={args.use_analytic_jac}",
        f"use_jac_sparsity={args.use_jac_sparsity}",
        f"doppler_between_sigma_mps={args.doppler_between_sigma_mps}",
        f"mhe_doppler_cov_scale={args.mhe_doppler_cov_scale}  # ignored by C++-aligned scalar Doppler weighting",
        f"mhe_doppler_factors={'between_position_and_direct_velocity' if args.mhe_use_doppler_direct_velocity else 'between_position_only'}",
        "mhe_doppler_residual_norm_gate=disabled",
        "doppler_weight_rule=scalar_sigma_max_config_and_epoch_std",
        f"mhe_dynamics_weight_mode={args.mhe_dynamics_weight_mode}",
        f"mhe_motion_position_std_m={args.mhe_motion_position_std_m}",
        f"mhe_motion_velocity_std_mps={args.mhe_motion_velocity_std_mps}",
        f"mhe_motion_attitude_std_deg={args.mhe_motion_attitude_std_deg}",
        f"mhe_gyro_bias_rw_std_radps_sqrt_s={args.mhe_gyro_bias_rw_std_radps_sqrt_s}",
        f"mhe_accel_bias_rw_std_mps2_sqrt_s={args.mhe_accel_bias_rw_std_mps2_sqrt_s}",
        f"mhe_clock_bias_rw_std_m_sqrt_s={args.mhe_clock_bias_rw_std_m_sqrt_s}",
        f"mhe_clock_drift_rw_std_mps_sqrt_s={args.mhe_clock_drift_rw_std_mps_sqrt_s}  # ignored: clock drift is not an error-state variable",
        f"mhe_q_acc_ins_cov_inflation={args.mhe_q_acc_ins_cov_inflation}",
        f"mhe_q_acc_ins_relative_eigen_floor={args.mhe_q_acc_ins_relative_eigen_floor}",
        f"mhe_q_acc_ins_edge_count={q_acc_ins_edge_count}",
        f"mhe_q_acc_ins_fallback_edge_count={q_acc_ins_fallback_edge_count}",
        f"mhe_q_acc_ins_floored_eigenvalue_count={q_acc_ins_floored_eigenvalue_count}",
        "mhe_q_acc_ins_condition_mean="
        + (
            f"{q_acc_ins_condition_sum / max(q_acc_ins_edge_count - q_acc_ins_fallback_edge_count, 1):.9e}"
            if q_acc_ins_edge_count > q_acc_ins_fallback_edge_count
            else "nan"
        ),
        f"mhe_q_acc_ins_condition_max={q_acc_ins_condition_max:.9e}",
        "mhe_solution_rejection_policy=disabled_by_default_to_match_cpp_solver_output_policy",
        f"mhe_max_node_dx_pos_m={args.mhe_max_node_dx_pos_m}",
        f"mhe_max_node_dx_vel_mps={args.mhe_max_node_dx_vel_mps}",
        f"mhe_max_node_dx_att_deg={args.mhe_max_node_dx_att_deg}",
        f"mhe_max_pseudorange_raw_rms_m={args.mhe_max_pseudorange_raw_rms_m}",
        f"pseudorange_weight_rule=cpp_tc_mhe_pseudorangeSigma",
        f"initial_position_source={wls_init.get('position_source', 'wls_first_valid_epoch') if wls_init is not None else 'config_fallback'}",
        f"initial_velocity_source={observable_init['velocity_source']}",
        f"initial_velocity_ned_mps={observable_init['velocity_ned'].tolist()}",
        f"initial_velocity_std_mps={observable_init['velocity_std_mps'].tolist()}",
        f"initial_speed_h_mps={observable_init['speed_h_mps']:.6f}",
        f"initial_attitude_source={observable_init['attitude_source']}",
        f"initial_yaw_source={observable_init['yaw_source']}",
        f"initial_attitude_rpy_deg={observable_init['attitude_rpy_deg'].tolist()}",
        f"initial_attitude_std_deg={observable_init['attitude_std_deg'].tolist()}",
        f"initial_attitude_fit_residual_mps2={observable_init['attitude_fit_residual_mps2']:.9f}",
        f"pr_use_paper_weight={args.pr_use_paper_weight}",
        f"pr_use_paper_covariance={args.pr_use_paper_covariance}",
        f"pr_base_sigma_m={args.pr_base_sigma_m}",
        f"pr_sigma_scale={args.pr_sigma_scale}",
        f"pr_min_elevation_deg={args.pr_min_elevation_deg}",
        f"pr_use_residual_adaptive_weight={args.pr_use_residual_adaptive_weight}",
        f"pr_residual_adaptive_threshold_sigma={args.pr_residual_adaptive_threshold_sigma}",
        f"pr_robust_loss={args.pr_robust_loss}",
        f"pr_robust_f_scale={args.pr_robust_f_scale}",
        f"mhe_err_h_rmse={_rms_from_rows(nav_rows, 'err_h_m'):.9e}",
        f"mhe_err_3d_rmse={_rms_from_rows(nav_rows, 'err_3d_m'):.9e}",
        f"mhe_vel_err_3d_rmse={_rms_from_rows(nav_rows, 'vel_err_3d_mps'):.9e}",
        f"profile_timing={args.profile_timing}",
        f"timing_propagation_s={timing_totals['propagation_s']:.9e}",
        f"timing_solve_total_s={timing_totals['solve_total_s']:.9e}",
        f"timing_least_squares_s={timing_totals['least_squares_s']:.9e}",
        f"timing_fun_s={timing_totals['fun_s']:.9e}",
        f"timing_jac_s={timing_totals['jac_s']:.9e}",
        f"timing_post_residual_s={timing_totals['post_residual_s']:.9e}",
        f"timing_schur_s={timing_totals['schur_s']:.9e}",
        f"timing_feedback_s={timing_totals['feedback_s']:.9e}",
        f"timing_summary_s={timing_totals['summary_s']:.9e}",
        f"timing_fun_calls={timing_totals['fun_calls']}",
        f"timing_jac_calls={timing_totals['jac_calls']}",
        *_factor_layout_averages(layout_rows),
        "",
        "[OUTPUTS]",
        f"nav={nav_path}",
        f"diagnostics={diag_path}",
        f"residual_layout={layout_path}",
    ]
    os.makedirs(out_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return summary_path, lines


def main():
    parser = argparse.ArgumentParser(description="Run experimental closed-loop TC-MHE.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--imu", default=None)
    parser.add_argument("--gnss-raw", default=None)
    parser.add_argument("--doppler", default=None)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--end-tow", type=float, default=None)
    parser.add_argument("--initial-clock-std-m", type=float, default=1.0e6)
    parser.add_argument("--initial-clock-drift-std-mps", type=float, default=100.0)
    parser.add_argument("--clock-bias-rw-m-sqrt-s", type=float, default=0.0)
    parser.add_argument("--clock-drift-rw-mps-sqrt-s", type=float, default=100.0)
    parser.add_argument("--doppler-max-res-norm", type=float, default=10.0)
    parser.add_argument("--doppler-between-sigma-mps", type=float, default=0.5)
    parser.add_argument("--mhe-doppler-cov-scale", type=float, default=25.0)
    parser.add_argument("--mhe-use-doppler-direct-velocity", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--mhe-dynamics-weight-mode",
        choices=("fixed", "q_acc_ins"),
        default="fixed",
        help="Use fixed C++-aligned process sigmas or propagated Q_acc for the 15 INS error states.",
    )
    parser.add_argument("--mhe-motion-position-std-m", type=float, default=0.3)
    parser.add_argument("--mhe-motion-velocity-std-mps", type=float, default=0.15)
    parser.add_argument("--mhe-motion-attitude-std-deg", type=float, default=2.0)
    parser.add_argument("--mhe-gyro-bias-rw-std-radps-sqrt-s", type=float, default=1.0e-4)
    parser.add_argument("--mhe-accel-bias-rw-std-mps2-sqrt-s", type=float, default=0.01)
    parser.add_argument("--mhe-clock-bias-rw-std-m-sqrt-s", type=float, default=1.0e6)
    parser.add_argument("--mhe-clock-drift-rw-std-mps-sqrt-s", type=float, default=1.0e6)
    parser.add_argument("--mhe-q-acc-ins-cov-inflation", type=float, default=1.0)
    parser.add_argument("--mhe-q-acc-ins-relative-eigen-floor", type=float, default=1.0e-9)
    parser.add_argument("--mhe-max-node-dx-pos-m", type=float, default=200.0)
    parser.add_argument("--mhe-max-node-dx-vel-mps", type=float, default=30.0)
    parser.add_argument("--mhe-max-node-dx-att-deg", type=float, default=45.0)
    parser.add_argument("--mhe-max-pseudorange-raw-rms-m", type=float, default=1000.0)
    parser.add_argument("--mhe-enable-solution-rejection", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reset-prior-on-failure", action=argparse.BooleanOptionalAction, default=True)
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
    parser.add_argument(
        "--pr-robust-loss",
        choices=("none", "linear", "huber", "soft_l1", "cauchy", "arctan"),
        default="none",
        help="Robust loss applied only to whitened pseudorange residuals.",
    )
    parser.add_argument("--pr-robust-f-scale", type=float, default=1.0)
    parser.add_argument("--max-nfev", type=int, default=4)
    parser.add_argument(
        "--loss",
        choices=("linear", "soft_l1", "huber", "cauchy", "arctan"),
        default="linear",
        help="SciPy least_squares robust loss. Applies to the full weighted residual vector.",
    )
    parser.add_argument("--loss-f-scale", type=float, default=1.0)
    parser.add_argument("--gnss-min-elevation-deg", type=float, default=0.0)
    parser.add_argument("--gnss-postfit-reject-m", type=float, default=0.0)
    parser.add_argument("--gnss-qc-iterations", type=int, default=2)
    parser.add_argument("--use-analytic-jac", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-jac-sparsity", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--xtol", type=float, default=1.0e-6)
    parser.add_argument("--ftol", type=float, default=1.0e-6)
    parser.add_argument("--gtol", type=float, default=1.0e-6)
    parser.add_argument("--schur-damping", type=float, default=1.0e-9)
    parser.add_argument("--profile-timing", action="store_true")
    parser.add_argument("--imu-time-tolerance", type=float, default=0.002)
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    parser.add_argument("--estimate-static-imu-bias", action="store_true")
    parser.add_argument("--static-bias-duration-s", type=float, default=30.0)
    parser.add_argument("--init-align-duration-s", type=float, default=5.0)
    parser.add_argument("--init-yaw-speed-threshold-mps", type=float, default=1.0)
    parser.add_argument("--init-static-yaw-std-deg", type=float, default=90.0)
    parser.add_argument("--init-moving-yaw-std-deg", type=float, default=10.0)
    parser.add_argument("--init-roll-pitch-std-deg", type=float, default=5.0)
    parser.add_argument("--init-fallback-velocity-std-mps", type=float, default=3.0)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    summary_path, lines = run_closed_loop(args)
    _print_run_summary("TC_MHE_CLOSED_LOOP", "MHE", summary_path, lines)


if __name__ == "__main__":
    main()
