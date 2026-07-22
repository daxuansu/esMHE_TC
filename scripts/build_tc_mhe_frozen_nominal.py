#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Build frozen-nominal TC-MHE window data.

This is an experimental staging script, not the final closed-loop MHE.  It
freezes the EKF/INS nominal trajectory at GNSS epochs and exports the node,
process-edge, and window factor bookkeeping needed by the first MHE residual
tests.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
from scipy.optimize import least_squares


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common.earth import Earth  # noqa: E402
from fileio.imufileloader import ImuFileLoader  # noqa: E402
from gnss.measurement import build_preprocessed_tc_measurements  # noqa: E402
from ins.mechanization import INSMech  # noqa: E402
from tc_ekf.error_state import (  # noqa: E402
    ERR_STATE_SIZE,
    compute_error_transition_and_noise,
    doppler_velocity_error_state_update,
    feedback_error_state,
    initial_error_covariance,
    parse_xsens_imu_noise,
    pseudorange_error_state_update,
)
from tc_mhe.frozen_residuals import (  # noqa: E402
    FrozenMheEdge,
    FrozenMheNode,
    error_state_fd_steps,
    finite_difference_jacobian,
    frozen_window_residuals,
    residual_summary,
    schur_marginalize_first_node,
)

from run_tc_kf_stage3 import (  # noqa: E402
    _apply_imu_bias,
    _copy_imu,
    _copy_pva,
    _ecef_cov_to_ned,
    _estimate_static_imu_bias,
    _estimate_wls_initialization,
    _init_pva_from_config,
    _load_config,
    _load_reference,
    _nearest_reference,
    _resolve_project_path,
)


def _write_csv(path: str, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _mat_stats(M: np.ndarray) -> dict:
    M = 0.5 * (np.asarray(M, dtype=float) + np.asarray(M, dtype=float).T)
    if M.size == 0:
        return {"trace": np.nan, "eig_min": np.nan, "eig_max": np.nan, "cond": np.nan}
    try:
        eig = np.linalg.eigvalsh(M)
        eig_pos = eig[eig > 1.0e-18]
        cond = np.nan if eig_pos.size == 0 else float(np.max(eig_pos) / np.min(eig_pos))
        return {
            "trace": float(np.trace(M)),
            "eig_min": float(np.min(eig)),
            "eig_max": float(np.max(eig)),
            "cond": cond,
        }
    except np.linalg.LinAlgError:
        return {"trace": float(np.trace(M)), "eig_min": np.nan, "eig_max": np.nan, "cond": np.nan}


def _rms_from_rows(rows: list[dict], key: str) -> float:
    vals = []
    for row in rows:
        try:
            v = float(row.get(key, np.nan))
        except (TypeError, ValueError):
            v = np.nan
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return np.nan
    arr = np.asarray(vals, dtype=float)
    return float(np.sqrt(np.mean(arr * arr)))


def _has_valid_doppler(meas, min_sats: int = 4, max_frontend_res_norm: float = 10.0) -> bool:
    vel_e = getattr(meas, "doppler_velocity_ecef", None)
    used = int(getattr(meas, "doppler_used_sats", 0) or 0)
    if vel_e is None or used < min_sats:
        return False
    return bool(np.all(np.isfinite(np.asarray(vel_e, dtype=float).reshape(3))))


def _node_row(index: int, meas, pva, P, clock_gps, clock_bds, clock_drift_gps, clock_drift_bds, gyro_bias, acc_bias):
    ecef = Earth.blh2ecef(pva.pos)
    return {
        "node_index": index,
        "tow": f"{float(meas.tow):.3f}",
        "num_obs": len(getattr(meas, "observations", [])),
        "num_gps": int(getattr(meas, "num_gps", 0)),
        "num_bds": int(getattr(meas, "num_bds", 0)),
        "has_doppler": int(_has_valid_doppler(meas)),
        "lat_deg": f"{np.degrees(pva.pos[0]):.12f}",
        "lon_deg": f"{np.degrees(pva.pos[1]):.12f}",
        "height_m": f"{pva.pos[2]:.6f}",
        "ecef_x_m": f"{ecef[0]:.6f}",
        "ecef_y_m": f"{ecef[1]:.6f}",
        "ecef_z_m": f"{ecef[2]:.6f}",
        "vel_n_mps": f"{pva.vel[0]:.6f}",
        "vel_e_mps": f"{pva.vel[1]:.6f}",
        "vel_d_mps": f"{pva.vel[2]:.6f}",
        "roll_deg": f"{np.degrees(pva.att.euler[0]):.9f}",
        "pitch_deg": f"{np.degrees(pva.att.euler[1]):.9f}",
        "yaw_deg": f"{np.degrees(pva.att.euler[2]):.9f}",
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
        "cov_trace": f"{np.trace(P):.9e}",
        "cov_pos_std_n_m": f"{np.sqrt(max(P[0, 0], 0.0)):.6f}",
        "cov_pos_std_e_m": f"{np.sqrt(max(P[1, 1], 0.0)):.6f}",
        "cov_pos_std_d_m": f"{np.sqrt(max(P[2, 2], 0.0)):.6f}",
    }


def _edge_row(from_idx: int, to_idx: int, from_tow: float, to_tow: float, imu_steps: int, Phi_acc, Q_acc):
    q_stats = _mat_stats(Q_acc)
    return {
        "from_node": from_idx,
        "to_node": to_idx,
        "from_tow": f"{from_tow:.3f}",
        "to_tow": f"{to_tow:.3f}",
        "dt_s": f"{to_tow - from_tow:.6f}",
        "imu_steps": imu_steps,
        "phi_fro_norm": f"{np.linalg.norm(Phi_acc):.9e}",
        "q_trace": f"{q_stats['trace']:.9e}",
        "q_eig_min": f"{q_stats['eig_min']:.9e}",
        "q_eig_max": f"{q_stats['eig_max']:.9e}",
        "q_cond_pos": f"{q_stats['cond']:.9e}",
    }


def _build_window_rows(nodes: list[dict], edges: list[dict], window_size: int):
    rows = []
    if window_size < 2:
        raise ValueError("window_size must be >= 2")
    edge_by_to = {int(e["to_node"]): e for e in edges}
    for start in range(0, max(0, len(nodes) - window_size + 1)):
        end = start + window_size - 1
        node_slice = nodes[start : end + 1]
        dyn_edges = [edge_by_to[i] for i in range(start + 1, end + 1) if i in edge_by_to]
        q_conds = np.asarray([float(e["q_cond_pos"]) for e in dyn_edges], dtype=float)
        psr_count = sum(int(n["num_obs"]) for n in node_slice)
        doppler_count = 0
        for i in range(start, end):
            if int(nodes[i]["has_doppler"]) and int(nodes[i + 1]["has_doppler"]):
                doppler_count += 1
        rows.append(
            {
                "window_index": start,
                "start_node": start,
                "end_node": end,
                "start_tow": node_slice[0]["tow"],
                "end_tow": node_slice[-1]["tow"],
                "num_nodes": window_size,
                "prior_dim": ERR_STATE_SIZE,
                "num_dyn_factors": len(dyn_edges),
                "num_pseudorange_factors": psr_count,
                "num_doppler_between_factors": doppler_count,
                "dyn_q_cond_max": "nan" if q_conds.size == 0 else f"{np.nanmax(q_conds):.9e}",
                "dyn_q_cond_median": "nan" if q_conds.size == 0 else f"{np.nanmedian(q_conds):.9e}",
            }
        )
    return rows


def _expand_window_dx(var: np.ndarray, num_nodes: int, fix_first_node: bool) -> np.ndarray:
    if fix_first_node:
        dx = np.zeros((num_nodes, ERR_STATE_SIZE), dtype=float)
        if num_nodes > 1:
            dx[1:, :] = np.asarray(var, dtype=float).reshape(num_nodes - 1, ERR_STATE_SIZE)
        return dx.reshape(-1)
    return np.asarray(var, dtype=float).reshape(num_nodes, ERR_STATE_SIZE).reshape(-1)


def _window_optimization_rows(
    windows: list[dict],
    node_objs: list[FrozenMheNode],
    edge_objs: list[FrozenMheEdge],
    args,
):
    rows = []
    schur_rows = []
    max_opt_windows = 0 if args.optimize_windows is None else min(len(windows), max(0, args.optimize_windows))
    max_schur_windows = 0 if args.schur_windows is None else min(max_opt_windows, max(0, args.schur_windows))
    for win in windows[:max_opt_windows]:
        start = int(win["start_node"])
        end = int(win["end_node"])
        local_nodes = node_objs[start : end + 1]
        local_edges = [
            FrozenMheEdge(
                from_index=e.from_index - start,
                to_index=e.to_index - start,
                phi=e.phi,
                q=e.q,
                imu_steps=e.imu_steps,
            )
            for e in edge_objs[start:end]
        ]
        num_nodes = len(local_nodes)
        var_dim = (num_nodes - 1 if args.fix_first_node else num_nodes) * ERR_STATE_SIZE
        x0 = np.zeros(var_dim, dtype=float)

        def fun(var):
            dx_flat = _expand_window_dx(var, num_nodes, args.fix_first_node)
            weighted, _ = frozen_window_residuals(
                local_nodes,
                local_edges,
                dx_flat=dx_flat,
                doppler_sigma_mps=args.doppler_between_sigma_mps,
                doppler_max_res_norm=args.doppler_max_res_norm,
            )
            return weighted["total"]

        r0 = fun(x0)
        cost0 = 0.5 * float(np.dot(r0, r0))
        try:
            sol = least_squares(
                fun,
                x0,
                method="trf",
                max_nfev=args.optimize_max_nfev,
                xtol=args.optimize_xtol,
                ftol=args.optimize_ftol,
                gtol=args.optimize_gtol,
                x_scale="jac",
            )
            dx_opt = _expand_window_dx(sol.x, num_nodes, args.fix_first_node)
            weighted, raw = frozen_window_residuals(
                local_nodes,
                local_edges,
                dx_flat=dx_opt,
                doppler_sigma_mps=args.doppler_between_sigma_mps,
                doppler_max_res_norm=args.doppler_max_res_norm,
            )
            vals = residual_summary(weighted, raw)
            cost1 = float(sol.cost)
            status = int(sol.status)
            message = str(sol.message).replace("\n", " ")
            nfev = int(sol.nfev)
            opt_norm = float(np.linalg.norm(dx_opt))
            opt_pos_norm_max = float(np.max(np.linalg.norm(dx_opt.reshape(num_nodes, ERR_STATE_SIZE)[:, 0:3], axis=1)))
            opt_clk_abs_max = float(
                np.max(np.abs(dx_opt.reshape(num_nodes, ERR_STATE_SIZE)[:, [15, 16]]))
            )
            if len(schur_rows) < max_schur_windows:
                def full_fun(dx_flat):
                    weighted, _ = frozen_window_residuals(
                        local_nodes,
                        local_edges,
                        dx_flat=dx_flat,
                        doppler_sigma_mps=args.doppler_between_sigma_mps,
                        doppler_max_res_norm=args.doppler_max_res_norm,
                    )
                    return weighted["total"]

                J, r_lin = finite_difference_jacobian(
                    full_fun,
                    dx_opt,
                    steps=error_state_fd_steps(num_nodes),
                )
                H_prior, g_prior, H_full, _ = schur_marginalize_first_node(
                    J,
                    r_lin,
                    node_dim=ERR_STATE_SIZE,
                    damping=args.schur_damping,
                )
                H_stats = _mat_stats(H_prior)
                H_full_stats = _mat_stats(H_full)
                schur_rows.append(
                    {
                        "window_index": win["window_index"],
                        "start_node": start,
                        "marginalized_node": start,
                        "remaining_nodes": num_nodes - 1,
                        "full_dim": num_nodes * ERR_STATE_SIZE,
                        "prior_dim": H_prior.shape[0],
                        "residual_dim": int(r_lin.size),
                        "linearized_cost": f"{0.5 * float(np.dot(r_lin, r_lin)):.9e}",
                        "full_H_trace": f"{H_full_stats['trace']:.9e}",
                        "full_H_eig_min": f"{H_full_stats['eig_min']:.9e}",
                        "full_H_eig_max": f"{H_full_stats['eig_max']:.9e}",
                        "full_H_cond_pos": f"{H_full_stats['cond']:.9e}",
                        "prior_H_trace": f"{H_stats['trace']:.9e}",
                        "prior_H_eig_min": f"{H_stats['eig_min']:.9e}",
                        "prior_H_eig_max": f"{H_stats['eig_max']:.9e}",
                        "prior_H_cond_pos": f"{H_stats['cond']:.9e}",
                        "prior_g_norm": f"{np.linalg.norm(g_prior):.9e}",
                        "prior_g_max_abs": f"{np.max(np.abs(g_prior)):.9e}",
                    }
                )
        except Exception as exc:  # Keep batch diagnostics alive when one window is singular.
            vals = {}
            cost1 = np.nan
            status = -999
            message = repr(exc)
            nfev = 0
            opt_norm = np.nan
            opt_pos_norm_max = np.nan
            opt_clk_abs_max = np.nan

        row = {
            "window_index": win["window_index"],
            "start_node": start,
            "end_node": end,
            "start_tow": win["start_tow"],
            "end_tow": win["end_tow"],
            "num_nodes": num_nodes,
            "fix_first_node": int(args.fix_first_node),
            "var_dim": var_dim,
            "residual_dim": int(r0.size),
            "cost_before": f"{cost0:.9e}",
            "cost_after": "nan" if not np.isfinite(cost1) else f"{cost1:.9e}",
            "cost_drop_pct": "nan" if not (np.isfinite(cost1) and cost0 > 0.0) else f"{(cost0 - cost1) / cost0 * 100.0:.6f}",
            "nfev": nfev,
            "status": status,
            "dx_norm": "nan" if not np.isfinite(opt_norm) else f"{opt_norm:.9e}",
            "dx_pos_norm_max_m": "nan" if not np.isfinite(opt_pos_norm_max) else f"{opt_pos_norm_max:.9e}",
            "dx_clock_abs_max_m": "nan" if not np.isfinite(opt_clk_abs_max) else f"{opt_clk_abs_max:.9e}",
            "message": message,
        }
        for key in (
            "prior_rms",
            "dynamics_rms",
            "pseudorange_rms",
            "doppler_rms",
            "total_rms",
            "prior_raw_rms",
            "dynamics_raw_rms",
            "pseudorange_raw_rms",
            "doppler_raw_rms",
        ):
            val = vals.get(key, np.nan)
            row[f"after_{key}"] = "nan" if not np.isfinite(val) else f"{float(val):.9e}"
        rows.append(row)
    return rows, schur_rows


def _sliding_window_rows(
    windows: list[dict],
    node_objs: list[FrozenMheNode],
    edge_objs: list[FrozenMheEdge],
    ref_rows: list[dict],
    args,
):
    rows = []
    nav_rows = []
    max_windows = 0 if args.sliding_windows is None else min(len(windows), max(0, args.sliding_windows))
    information_prior = None
    for win in windows[:max_windows]:
        start = int(win["start_node"])
        end = int(win["end_node"])
        local_nodes = node_objs[start : end + 1]
        local_edges = [
            FrozenMheEdge(
                from_index=e.from_index - start,
                to_index=e.to_index - start,
                phi=e.phi,
                q=e.q,
                imu_steps=e.imu_steps,
            )
            for e in edge_objs[start:end]
        ]
        num_nodes = len(local_nodes)
        prior_in = information_prior
        x0 = np.zeros(num_nodes * ERR_STATE_SIZE, dtype=float)
        if prior_in is not None and len(prior_in) >= 3:
            prior_dim = int(np.asarray(prior_in[2]).size)
            x0[:prior_dim] = np.asarray(prior_in[2], dtype=float).reshape(-1)

        use_initial_anchor = prior_in is None

        def fun(dx_flat):
            weighted, _ = frozen_window_residuals(
                local_nodes,
                local_edges,
                dx_flat=dx_flat,
                doppler_sigma_mps=args.doppler_between_sigma_mps,
                doppler_max_res_norm=args.doppler_max_res_norm,
                include_first_node_prior=use_initial_anchor,
                information_prior=prior_in,
            )
            return weighted["total"]

        r0 = fun(x0)
        cost0 = 0.5 * float(np.dot(r0, r0))
        status = -999
        message = ""
        nfev = 0
        cost1 = np.nan
        dx_opt = x0.copy()
        H_prior = None
        g_prior = None
        x_ref = None
        try:
            sol = least_squares(
                fun,
                x0,
                method="trf",
                max_nfev=args.sliding_max_nfev,
                xtol=args.optimize_xtol,
                ftol=args.optimize_ftol,
                gtol=args.optimize_gtol,
                x_scale="jac",
            )
            dx_opt = np.asarray(sol.x, dtype=float).reshape(-1)
            cost1 = float(sol.cost)
            status = int(sol.status)
            message = str(sol.message).replace("\n", " ")
            nfev = int(sol.nfev)

            J, r_lin = finite_difference_jacobian(
                fun,
                dx_opt,
                steps=error_state_fd_steps(num_nodes),
            )
            H_prior, g_prior, _, _ = schur_marginalize_first_node(
                J,
                r_lin,
                node_dim=ERR_STATE_SIZE,
                damping=args.schur_damping,
            )
            x_ref = dx_opt[ERR_STATE_SIZE:].copy()
            information_prior = (H_prior, g_prior, x_ref)
        except Exception as exc:
            message = repr(exc)

        dx_nodes = dx_opt.reshape(num_nodes, ERR_STATE_SIZE)
        end_node = local_nodes[-1]
        end_dx = dx_nodes[-1]
        mhe_pos = Earth.local2global(end_node.pva.pos, end_dx[0:3])
        mhe_vel = np.asarray(end_node.pva.vel, dtype=float).reshape(3) + end_dx[3:6]
        nominal_pos = np.asarray(end_node.pva.pos, dtype=float).reshape(3)
        nominal_vel = np.asarray(end_node.pva.vel, dtype=float).reshape(3)
        ref, ref_dt = _nearest_reference(ref_rows, end_node.tow, args.max_ref_dt) if ref_rows else (None, np.nan)
        if ref is not None:
            nominal_err = Earth.global2local(ref["blh"], nominal_pos)
            mhe_err = Earth.global2local(ref["blh"], mhe_pos)
            ref_vel = np.asarray(ref.get("vel_ned", np.full(3, np.nan)), dtype=float).reshape(3)
            nominal_vel_err = nominal_vel - ref_vel
            mhe_vel_err = mhe_vel - ref_vel
        else:
            nominal_err = np.full(3, np.nan)
            mhe_err = np.full(3, np.nan)
            nominal_vel_err = np.full(3, np.nan)
            mhe_vel_err = np.full(3, np.nan)

        weighted, raw = frozen_window_residuals(
            local_nodes,
            local_edges,
            dx_flat=dx_opt,
            doppler_sigma_mps=args.doppler_between_sigma_mps,
            doppler_max_res_norm=args.doppler_max_res_norm,
            include_first_node_prior=use_initial_anchor,
            information_prior=prior_in,
        )
        vals = residual_summary(weighted, raw)
        H_stats = _mat_stats(H_prior) if H_prior is not None else {"trace": np.nan, "eig_min": np.nan, "eig_max": np.nan, "cond": np.nan}
        rows.append(
            {
                "window_index": win["window_index"],
                "start_node": start,
                "end_node": end,
                "start_tow": win["start_tow"],
                "end_tow": win["end_tow"],
                "num_nodes": num_nodes,
                "used_initial_anchor": int(use_initial_anchor),
                "prior_in_dim": 0 if prior_in is None else int(prior_in[0].shape[0]),
                "prior_out_dim": 0 if H_prior is None else int(H_prior.shape[0]),
                "cost_before": f"{cost0:.9e}",
                "cost_after": "nan" if not np.isfinite(cost1) else f"{cost1:.9e}",
                "cost_drop_pct": "nan" if not (np.isfinite(cost1) and cost0 > 0.0) else f"{(cost0 - cost1) / cost0 * 100.0:.6f}",
                "nfev": nfev,
                "status": status,
                "dx_pos_norm_max_m": f"{np.max(np.linalg.norm(dx_nodes[:, 0:3], axis=1)):.9e}",
                "dx_clock_abs_max_m": f"{np.max(np.abs(dx_nodes[:, [15, 16]])):.9e}",
                "after_total_rms": "nan" if not np.isfinite(vals.get("total_rms", np.nan)) else f"{vals['total_rms']:.9e}",
                "after_pseudorange_raw_rms": "nan" if not np.isfinite(vals.get("pseudorange_raw_rms", np.nan)) else f"{vals['pseudorange_raw_rms']:.9e}",
                "after_doppler_raw_rms": "nan" if not np.isfinite(vals.get("doppler_raw_rms", np.nan)) else f"{vals['doppler_raw_rms']:.9e}",
                "prior_out_H_trace": f"{H_stats['trace']:.9e}",
                "prior_out_H_eig_min": f"{H_stats['eig_min']:.9e}",
                "prior_out_H_eig_max": f"{H_stats['eig_max']:.9e}",
                "prior_out_H_cond_pos": f"{H_stats['cond']:.9e}",
                "prior_out_g_norm": "nan" if g_prior is None else f"{np.linalg.norm(g_prior):.9e}",
                "prior_out_x_ref_norm": "nan" if x_ref is None else f"{np.linalg.norm(x_ref):.9e}",
                "message": message,
            }
        )
        nav_rows.append(
            {
                "window_index": win["window_index"],
                "end_node": end,
                "tow": f"{end_node.tow:.3f}",
                "ref_dt_s": "nan" if not np.isfinite(ref_dt) else f"{ref_dt:.6f}",
                "mhe_lat_deg": f"{np.degrees(mhe_pos[0]):.12f}",
                "mhe_lon_deg": f"{np.degrees(mhe_pos[1]):.12f}",
                "mhe_height_m": f"{mhe_pos[2]:.6f}",
                "mhe_vel_n_mps": f"{mhe_vel[0]:.6f}",
                "mhe_vel_e_mps": f"{mhe_vel[1]:.6f}",
                "mhe_vel_d_mps": f"{mhe_vel[2]:.6f}",
                "nominal_lat_deg": f"{np.degrees(nominal_pos[0]):.12f}",
                "nominal_lon_deg": f"{np.degrees(nominal_pos[1]):.12f}",
                "nominal_height_m": f"{nominal_pos[2]:.6f}",
                "mhe_err_n_m": "nan" if not np.isfinite(mhe_err[0]) else f"{mhe_err[0]:.6f}",
                "mhe_err_e_m": "nan" if not np.isfinite(mhe_err[1]) else f"{mhe_err[1]:.6f}",
                "mhe_err_d_m": "nan" if not np.isfinite(mhe_err[2]) else f"{mhe_err[2]:.6f}",
                "mhe_err_h_m": "nan" if not np.all(np.isfinite(mhe_err[:2])) else f"{np.linalg.norm(mhe_err[:2]):.6f}",
                "mhe_err_3d_m": "nan" if not np.all(np.isfinite(mhe_err)) else f"{np.linalg.norm(mhe_err):.6f}",
                "nominal_err_n_m": "nan" if not np.isfinite(nominal_err[0]) else f"{nominal_err[0]:.6f}",
                "nominal_err_e_m": "nan" if not np.isfinite(nominal_err[1]) else f"{nominal_err[1]:.6f}",
                "nominal_err_d_m": "nan" if not np.isfinite(nominal_err[2]) else f"{nominal_err[2]:.6f}",
                "nominal_err_h_m": "nan" if not np.all(np.isfinite(nominal_err[:2])) else f"{np.linalg.norm(nominal_err[:2]):.6f}",
                "nominal_err_3d_m": "nan" if not np.all(np.isfinite(nominal_err)) else f"{np.linalg.norm(nominal_err):.6f}",
                "mhe_vel_err_h_mps": "nan" if not np.all(np.isfinite(mhe_vel_err[:2])) else f"{np.linalg.norm(mhe_vel_err[:2]):.6f}",
                "mhe_vel_err_3d_mps": "nan" if not np.all(np.isfinite(mhe_vel_err)) else f"{np.linalg.norm(mhe_vel_err):.6f}",
                "nominal_vel_err_h_mps": "nan" if not np.all(np.isfinite(nominal_vel_err[:2])) else f"{np.linalg.norm(nominal_vel_err[:2]):.6f}",
                "nominal_vel_err_3d_mps": "nan" if not np.all(np.isfinite(nominal_vel_err)) else f"{np.linalg.norm(nominal_vel_err):.6f}",
                "dx_end_pos_norm_m": f"{np.linalg.norm(end_dx[0:3]):.9e}",
                "dx_end_vel_norm_mps": f"{np.linalg.norm(end_dx[3:6]):.9e}",
                "dx_end_clock_gps_m": f"{end_dx[15]:.9e}",
                "dx_end_clock_bds_m": f"{end_dx[16]:.9e}",
            }
        )
    return rows, nav_rows


def build_frozen_nominal(args):
    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    process_cfg = cfg.get("process", {})
    gnss_cfg = cfg.get("gnss", {})

    imu_path = _resolve_project_path(args.imu or data_cfg["imu_path"])
    gnss_raw_path = _resolve_project_path(args.gnss_raw or data_cfg["gnss_raw_path"])
    doppler_path = _resolve_project_path(args.doppler or data_cfg.get("doppler_path", ""))
    truth_path = _resolve_project_path(args.truth or data_cfg.get("truth_path", ""))
    out_dir = _resolve_project_path(args.out_dir or os.path.join(data_cfg.get("output_dir", "./outputs"), "tc_mhe_frozen_nominal"))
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
    if args.estimate_static_imu_bias:
        gyro_bias, acc_bias, _ = _estimate_static_imu_bias(imu_path, pva_ins, args.static_bias_duration_s)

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
        cfg,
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

    nodes: list[dict] = []
    edges: list[dict] = []
    node_objs: list[FrozenMheNode] = []
    edge_objs: list[FrozenMheEdge] = []
    Phi_acc = np.eye(ERR_STATE_SIZE)
    Q_acc = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE), dtype=float)
    edge_imu_steps = 0
    propagated_imu = 0
    failed_updates = 0
    doppler_updates = 0

    for meas in meas_seq:
        while imucur is not None and imucur.time <= meas.tow + args.imu_time_tolerance:
            if imucur.time >= start_tow - args.imu_time_tolerance:
                imupre_corr = _apply_imu_bias(_copy_imu(imupre), gyro_bias, acc_bias)
                imucur_corr = _apply_imu_bias(_copy_imu(imucur), gyro_bias, acc_bias)
                Phi_step, Q_step = compute_error_transition_and_noise(pva_kf, imucur_corr, imu_noise)
                Phi_acc = Phi_step @ Phi_acc
                Q_acc = Phi_step @ Q_acc @ Phi_step.T + Q_step
                Q_acc = 0.5 * (Q_acc + Q_acc.T)
                P = Phi_step @ P @ Phi_step.T + Q_step
                P = 0.5 * (P + P.T)
                pva_ins = INSMech.insMech(pva_ins, imupre_corr, imucur_corr)
                pva_kf = INSMech.insMech(pva_kf, imupre_corr, imucur_corr)
                clock_gps += clock_drift_gps * imucur_corr.dt
                clock_bds += clock_drift_bds * imucur_corr.dt
                propagated_imu += 1
                edge_imu_steps += 1
            imupre = imucur
            imucur = imu_loader.next()

        upd = pseudorange_error_state_update(P, pva_kf, clock_gps, clock_bds, meas)
        if upd is None:
            failed_updates += 1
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
            doppler_updates += 1
            P = dop_upd["covariance"]
            pva_kf, clock_gps, clock_bds, gyro_bias, acc_bias, clock_drift_gps, clock_drift_bds = feedback_error_state(
                pva_kf, dop_upd["dx"], clock_gps, clock_bds, gyro_bias, acc_bias, clock_drift_gps, clock_drift_bds
            )

        node_idx = len(nodes)
        if node_idx > 0:
            prev_tow = float(nodes[-1]["tow"])
            edges.append(_edge_row(node_idx - 1, node_idx, prev_tow, float(meas.tow), edge_imu_steps, Phi_acc, Q_acc))
            edge_objs.append(
                FrozenMheEdge(
                    from_index=node_idx - 1,
                    to_index=node_idx,
                    phi=Phi_acc.copy(),
                    q=Q_acc.copy(),
                    imu_steps=edge_imu_steps,
                )
            )
        nodes.append(
            _node_row(
                node_idx,
                meas,
                pva_kf,
                P,
                clock_gps,
                clock_bds,
                clock_drift_gps,
                clock_drift_bds,
                gyro_bias,
                acc_bias,
            )
        )
        node_objs.append(
            FrozenMheNode(
                tow=float(meas.tow),
                measurement=meas,
                pva=_copy_pva(pva_kf),
                covariance=P.copy(),
                clock_gps_m=float(clock_gps),
                clock_bds_m=float(clock_bds),
                clock_drift_gps_mps=float(clock_drift_gps),
                clock_drift_bds_mps=float(clock_drift_bds),
                gyro_bias_radps=gyro_bias.copy(),
                acc_bias_mps2=acc_bias.copy(),
            )
        )
        Phi_acc = np.eye(ERR_STATE_SIZE)
        Q_acc = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE), dtype=float)
        edge_imu_steps = 0

    windows = _build_window_rows(nodes, edges, args.window_size)
    residual_rows = []
    max_diag_windows = len(windows) if args.residual_windows is None else min(len(windows), max(0, args.residual_windows))
    for win in windows[:max_diag_windows]:
        start = int(win["start_node"])
        end = int(win["end_node"])
        local_nodes = node_objs[start : end + 1]
        local_edges = [
            FrozenMheEdge(
                from_index=e.from_index - start,
                to_index=e.to_index - start,
                phi=e.phi,
                q=e.q,
                imu_steps=e.imu_steps,
            )
            for e in edge_objs[start:end]
        ]
        weighted, raw = frozen_window_residuals(
            local_nodes,
            local_edges,
            doppler_sigma_mps=args.doppler_between_sigma_mps,
            doppler_max_res_norm=args.doppler_max_res_norm,
        )
        row = {
            "window_index": win["window_index"],
            "start_node": start,
            "end_node": end,
            "start_tow": win["start_tow"],
            "end_tow": win["end_tow"],
        }
        vals = residual_summary(weighted, raw)
        row.update({k: ("nan" if not np.isfinite(v) else f"{v:.9e}") if isinstance(v, float) else v for k, v in vals.items()})
        residual_rows.append(row)
    optimization_rows, schur_rows = _window_optimization_rows(windows, node_objs, edge_objs, args)
    sliding_rows, sliding_nav_rows = _sliding_window_rows(windows, node_objs, edge_objs, ref_rows, args)

    nodes_path = os.path.join(out_dir, "mhe_frozen_nodes.csv")
    edges_path = os.path.join(out_dir, "mhe_frozen_edges.csv")
    windows_path = os.path.join(out_dir, "mhe_frozen_windows.csv")
    residuals_path = os.path.join(out_dir, "mhe_frozen_residual_diagnostics.csv")
    optimization_path = os.path.join(out_dir, "mhe_frozen_optimization_diagnostics.csv")
    schur_path = os.path.join(out_dir, "mhe_frozen_schur_diagnostics.csv")
    sliding_path = os.path.join(out_dir, "mhe_frozen_sliding_diagnostics.csv")
    sliding_nav_path = os.path.join(out_dir, "mhe_frozen_sliding_nav.csv")
    summary_path = os.path.join(out_dir, "mhe_frozen_summary.txt")
    _write_csv(nodes_path, nodes)
    _write_csv(edges_path, edges)
    _write_csv(windows_path, windows)
    _write_csv(residuals_path, residual_rows)
    _write_csv(optimization_path, optimization_rows)
    _write_csv(schur_path, schur_rows)
    _write_csv(sliding_path, sliding_rows)
    _write_csv(sliding_nav_path, sliding_nav_rows)

    psr_total = sum(int(n["num_obs"]) for n in nodes)
    doppler_between_total = sum(
        1 for i in range(max(0, len(nodes) - 1)) if int(nodes[i]["has_doppler"]) and int(nodes[i + 1]["has_doppler"])
    )
    edge_q_cond = np.asarray([float(e["q_cond_pos"]) for e in edges], dtype=float) if edges else np.asarray([])
    lines = [
        "[TC_MHE_FROZEN_NOMINAL_STAGE_A]",
        "status=experimental_frozen_nominal_not_final_closed_loop_mhe",
        "nominal_source=EKF_INS_stage3_post_update_nodes",
        "mhe_target_dynamics=delta_x_next-Phi_acc*delta_x_current weighted by Q_acc",
        "mhe_target_pseudorange=corrected_pseudorange-(range+sagnac+receiver_clock) weighted by pseudorangeSigma(obs)",
        "mhe_target_doppler=ECEF_between_position_velocity-doppler_velocity_ecef weighted initially by sigma=0.6mps",
        f"window_size={args.window_size}",
        f"start_tow={start_tow:.3f}",
        f"end_tow={end_tow:.3f}",
        f"gnss_epochs_requested={len(meas_seq)}",
        f"nodes_exported={len(nodes)}",
        f"edges_exported={len(edges)}",
        f"windows_exported={len(windows)}",
        f"imu_steps_propagated={propagated_imu}",
        f"ekf_failed_pseudorange_updates={failed_updates}",
        f"ekf_doppler_velocity_updates_for_nominal={doppler_updates}",
        f"pseudorange_factors_total={psr_total}",
        f"doppler_between_factors_total={doppler_between_total}",
        f"residual_diagnostic_windows={len(residual_rows)}",
        f"optimization_diagnostic_windows={len(optimization_rows)}",
        f"schur_diagnostic_windows={len(schur_rows)}",
        f"sliding_diagnostic_windows={len(sliding_rows)}",
        f"sliding_nav_outputs={len(sliding_nav_rows)}",
        f"optimization_fix_first_node={args.fix_first_node}",
        f"optimization_max_nfev={args.optimize_max_nfev}",
        f"sliding_max_nfev={args.sliding_max_nfev}",
        f"schur_damping={args.schur_damping}",
        f"doppler_between_sigma_mps={args.doppler_between_sigma_mps}",
        f"mhe_end_err_h_rmse={_rms_from_rows(sliding_nav_rows, 'mhe_err_h_m'):.9e}",
        f"mhe_end_err_3d_rmse={_rms_from_rows(sliding_nav_rows, 'mhe_err_3d_m'):.9e}",
        f"nominal_end_err_h_rmse={_rms_from_rows(sliding_nav_rows, 'nominal_err_h_m'):.9e}",
        f"nominal_end_err_3d_rmse={_rms_from_rows(sliding_nav_rows, 'nominal_err_3d_m'):.9e}",
        f"mhe_end_vel_err_3d_rmse={_rms_from_rows(sliding_nav_rows, 'mhe_vel_err_3d_mps'):.9e}",
        f"nominal_end_vel_err_3d_rmse={_rms_from_rows(sliding_nav_rows, 'nominal_vel_err_3d_mps'):.9e}",
        f"edge_q_cond_median={np.nan if edge_q_cond.size == 0 else float(np.nanmedian(edge_q_cond)):.9e}",
        f"edge_q_cond_max={np.nan if edge_q_cond.size == 0 else float(np.nanmax(edge_q_cond)):.9e}",
        "",
        "[OUTPUTS]",
        f"nodes={nodes_path}",
        f"edges={edges_path}",
        f"windows={windows_path}",
        f"residual_diagnostics={residuals_path}",
        f"optimization_diagnostics={optimization_path}",
        f"schur_diagnostics={schur_path}",
        f"sliding_diagnostics={sliding_path}",
        f"sliding_nav={sliding_nav_path}",
    ]
    os.makedirs(out_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return summary_path, lines


def main():
    parser = argparse.ArgumentParser(description="Build frozen-nominal TC-MHE Stage A data.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--imu", default=None)
    parser.add_argument("--gnss-raw", default=None)
    parser.add_argument("--doppler", default=None)
    parser.add_argument("--truth", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--residual-windows", type=int, default=20)
    parser.add_argument("--optimize-windows", type=int, default=0)
    parser.add_argument("--schur-windows", type=int, default=0)
    parser.add_argument("--sliding-windows", type=int, default=0)
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--end-tow", type=float, default=None)
    parser.add_argument("--initial-clock-std-m", type=float, default=1.0e6)
    parser.add_argument("--initial-clock-drift-std-mps", type=float, default=100.0)
    parser.add_argument("--clock-bias-rw-m-sqrt-s", type=float, default=0.0)
    parser.add_argument("--clock-drift-rw-mps-sqrt-s", type=float, default=100.0)
    parser.add_argument("--doppler-cov-scale", type=float, default=25.0)
    parser.add_argument("--doppler-max-res-norm", type=float, default=10.0)
    parser.add_argument("--doppler-between-sigma-mps", type=float, default=0.6)
    parser.add_argument("--fix-first-node", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--optimize-max-nfev", type=int, default=20)
    parser.add_argument("--sliding-max-nfev", type=int, default=15)
    parser.add_argument("--optimize-xtol", type=float, default=1.0e-6)
    parser.add_argument("--optimize-ftol", type=float, default=1.0e-6)
    parser.add_argument("--optimize-gtol", type=float, default=1.0e-6)
    parser.add_argument("--schur-damping", type=float, default=1.0e-9)
    parser.add_argument("--doppler-full-error-feedback", action="store_true")
    parser.add_argument("--imu-time-tolerance", type=float, default=0.002)
    parser.add_argument("--max-ref-dt", type=float, default=0.51)
    parser.add_argument("--estimate-static-imu-bias", action="store_true")
    parser.add_argument("--static-bias-duration-s", type=float, default=30.0)
    args = parser.parse_args()

    summary_path, lines = build_frozen_nominal(args)
    print(f"[TC_MHE_FROZEN] summary={summary_path}")
    for line in lines:
        if (
            line.startswith("status=")
            or line.startswith("nodes_")
            or line.startswith("edges_")
            or line.startswith("windows_")
            or line.startswith("pseudorange_")
            or line.startswith("doppler_")
            or line.startswith("edge_q_")
            or line.startswith("imu_steps")
        ):
            print(line)


if __name__ == "__main__":
    main()
