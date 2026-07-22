#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Check analytic TC-MHE Jacobian against finite differences."""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from gnss.weighting import pseudorange_sigma_cpp  # noqa: E402
from tc_ekf.error_state import ERR_STATE_SIZE  # noqa: E402
from tc_mhe.frozen_residuals import (  # noqa: E402
    FrozenMheEdge,
    error_state_fd_steps,
    finite_difference_jacobian,
    frozen_window_residuals,
    frozen_window_residuals_and_sparse_jacobian,
)

from build_tc_mhe_frozen_nominal import _write_csv  # noqa: E402
from run_tc_mhe_closed_loop import (  # noqa: E402
    _local_edges,
    _make_node,
)
from run_tc_kf_stage3 import (  # noqa: E402
    _apply_imu_bias,
    _copy_imu,
    _ecef_cov_to_ned,
    _estimate_wls_initialization,
    _init_pva_from_config,
    _load_config,
    _resolve_project_path,
)
from common.earth import Earth  # noqa: E402
from fileio.imufileloader import ImuFileLoader  # noqa: E402
from gnss.measurement import build_preprocessed_tc_measurements  # noqa: E402
from ins.mechanization import INSMech  # noqa: E402
from tc_ekf.error_state import (  # noqa: E402
    compute_error_transition_and_noise,
    initial_error_covariance,
    parse_xsens_imu_noise,
)
from collections import deque  # noqa: E402


def _block_stats(name: str, A: np.ndarray, B: np.ndarray):
    D = A - B
    denom = max(float(np.linalg.norm(B)), 1.0e-12)
    abs_max = float(np.max(np.abs(D))) if D.size else 0.0
    return {
        "block": name,
        "rows": int(A.shape[0]),
        "cols": int(A.shape[1]),
        "fd_norm": f"{np.linalg.norm(B):.9e}",
        "analytic_norm": f"{np.linalg.norm(A):.9e}",
        "diff_norm": f"{np.linalg.norm(D):.9e}",
        "rel_diff_norm": f"{np.linalg.norm(D) / denom:.9e}",
        "max_abs_diff": f"{abs_max:.9e}",
    }


def _factor_row_slices(nodes, edges, residual_dim, information_prior=None, include_first_node_prior=True, doppler_max_res_norm=10.0):
    row = 0
    out = []
    if include_first_node_prior:
        out.append(("prior_initial", row, row + ERR_STATE_SIZE))
        row += ERR_STATE_SIZE
    elif information_prior is not None:
        H = np.asarray(information_prior[0], dtype=float)
        eig = np.linalg.eigvalsh(0.5 * (H + H.T))
        n = int(np.sum(eig > 1.0e-12))
        out.append(("prior_schur", row, row + n))
        row += n
    n = len(edges) * ERR_STATE_SIZE
    out.append(("dynamics", row, row + n))
    row += n
    n = 0
    for node in nodes:
        for obs in getattr(node.measurement, "observations", []):
            sigma = pseudorange_sigma_cpp(obs)
            pr = float(getattr(obs, "pseudorange", np.nan))
            sat = np.asarray(getattr(obs, "sat_xyz", np.full(3, np.nan)), dtype=float).reshape(3)
            if np.isfinite(sigma) and sigma > 0.0 and np.isfinite(pr) and np.all(np.isfinite(sat)):
                n += 1
    out.append(("pseudorange", row, row + n))
    row += n
    n = 0
    for i in range(len(nodes) - 1):
        meas = nodes[i + 1].measurement
        vel = getattr(meas, "doppler_velocity_ecef", None)
        used = int(getattr(meas, "doppler_used_sats", 0) or 0)
        ok = vel is not None and used >= 4
        if ok and np.all(np.isfinite(np.asarray(vel, dtype=float).reshape(3))):
            n += 3
    out.append(("doppler", row, row + n))
    row += n
    if row != residual_dim:
        out.append((f"row_mismatch_{row}_vs_{residual_dim}", row, residual_dim))
    return out


def _build_window(args):
    cfg = _load_config(args.config)
    data_cfg = cfg.get("data", {})
    process_cfg = cfg.get("process", {})
    gnss_cfg = cfg.get("gnss", {})
    imu_path = _resolve_project_path(args.imu or data_cfg["imu_path"])
    gnss_raw_path = _resolve_project_path(args.gnss_raw or data_cfg["gnss_raw_path"])
    doppler_path = _resolve_project_path(args.doppler or data_cfg.get("doppler_path", ""))
    systems = tuple(args.systems or gnss_cfg.get("systems", ("G", "C")))
    measurements = build_preprocessed_tc_measurements(
        gnss_raw_path,
        doppler_path=doppler_path if os.path.exists(doppler_path) else None,
        systems=systems,
    )
    start_tow = float(process_cfg.get("start_time", measurements[0].tow)) if args.start_tow is None else args.start_tow
    meas_seq = [m for m in measurements if m.tow >= start_tow]
    meas_seq = meas_seq[: max(args.window_size, args.window_start + args.window_size)]

    imu_loader = ImuFileLoader(imu_path, columns=9, rate=int(process_cfg.get("imu_rate_hz", 100)))
    imupre = imu_loader.next()
    imucur = imu_loader.next()
    pva = _init_pva_from_config(cfg)
    gyro_bias = np.zeros(3)
    acc_bias = np.zeros(3)
    clock_gps = 0.0
    clock_bds = 0.0
    clock_drift_gps = 0.0
    clock_drift_bds = 0.0
    wls_init = _estimate_wls_initialization(meas_seq, Earth.blh2ecef(pva.pos))
    if wls_init is not None:
        pva.pos = Earth.ecef2blh(wls_init["xyz"])
        clock_gps = wls_init["clock_gps_m"]
        clock_bds = wls_init["clock_bds_m"]
    position_cov_ned = _ecef_cov_to_ned(pva.pos, wls_init["cov_xyz"]) if wls_init is not None else None
    P = initial_error_covariance(
        cfg,
        wls_init["clock_std_gps_m"] if wls_init is not None else 1.0e6,
        wls_init["clock_std_bds_m"] if wls_init is not None else 1.0e6,
        wls_init["clock_drift_std_gps_mps"] if wls_init is not None else 100.0,
        wls_init["clock_drift_std_bds_mps"] if wls_init is not None else 100.0,
        position_cov_ned=position_cov_ned,
    )
    noise = parse_xsens_imu_noise(_resolve_project_path(data_cfg["imu_param_path"]))
    if wls_init is not None:
        noise.clock_bias_rw[:] = [wls_init["clock_bias_rw_gps_m_sqrt_s"], wls_init["clock_bias_rw_bds_m_sqrt_s"]]
        noise.clock_drift_rw[:] = [wls_init["clock_drift_rw_gps_mps_sqrt_s"], wls_init["clock_drift_rw_bds_mps_sqrt_s"]]

    nodes = deque()
    edges = deque()
    Phi_acc = np.eye(ERR_STATE_SIZE)
    Q_acc = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE))
    imu_steps = 0
    for meas in meas_seq:
        while imucur is not None and imucur.time <= meas.tow + args.imu_time_tolerance:
            if imucur.time >= start_tow - args.imu_time_tolerance:
                imupre_corr = _apply_imu_bias(_copy_imu(imupre), gyro_bias, acc_bias)
                imucur_corr = _apply_imu_bias(_copy_imu(imucur), gyro_bias, acc_bias)
                Phi, Q = compute_error_transition_and_noise(pva, imucur_corr, noise)
                Phi_acc = Phi @ Phi_acc
                Q_acc = Phi @ Q_acc @ Phi.T + Q
                P = Phi @ P @ Phi.T + Q
                P = 0.5 * (P + P.T)
                pva = INSMech.insMech(pva, imupre_corr, imucur_corr)
                clock_gps += clock_drift_gps * imucur_corr.dt
                clock_bds += clock_drift_bds * imucur_corr.dt
                imu_steps += 1
            imupre = imucur
            imucur = imu_loader.next()
        if nodes:
            edges.append(type("Edge", (), {})())
            edges[-1].from_index = len(nodes) - 1
            edges[-1].to_index = len(nodes)
            edges[-1].phi = Phi_acc.copy()
            edges[-1].q = Q_acc.copy()
            edges[-1].imu_steps = imu_steps
        nodes.append(_make_node(meas, pva, P, clock_gps, clock_bds, clock_drift_gps, clock_drift_bds, gyro_bias, acc_bias))
        Phi_acc = np.eye(ERR_STATE_SIZE)
        Q_acc = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE))
        imu_steps = 0

    all_nodes = list(nodes)
    all_edges = _local_edges(edges)
    s = args.window_start
    local_edges = [
        FrozenMheEdge(
            from_index=e.from_index - s,
            to_index=e.to_index - s,
            phi=e.phi,
            q=e.q,
            imu_steps=e.imu_steps,
        )
        for e in all_edges[s : s + args.window_size - 1]
    ]
    return all_nodes[s : s + args.window_size], local_edges


def main():
    parser = argparse.ArgumentParser(description="Check TC-MHE analytic Jacobian against finite differences.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--imu", default=None)
    parser.add_argument("--gnss-raw", default=None)
    parser.add_argument("--doppler", default=None)
    parser.add_argument("--systems", nargs="*", default=None)
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_DIR, "outputs", "tc_mhe_jacobian_check"))
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--window-start", type=int, default=0)
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--imu-time-tolerance", type=float, default=0.002)
    parser.add_argument("--doppler-max-res-norm", type=float, default=10.0)
    parser.add_argument("--doppler-between-sigma-mps", type=float, default=0.6)
    parser.add_argument("--mhe-dynamics-weight-mode", choices=("fixed", "q_acc_ins"), default="fixed")
    parser.add_argument("--mhe-q-acc-ins-cov-inflation", type=float, default=1.0)
    parser.add_argument("--mhe-q-acc-ins-relative-eigen-floor", type=float, default=1.0e-9)
    args = parser.parse_args()

    nodes, edges = _build_window(args)
    x0 = np.zeros(len(nodes) * ERR_STATE_SIZE)
    dynamics_weight_options = {
        "mode": str(args.mhe_dynamics_weight_mode),
        "q_acc_ins_cov_inflation": float(args.mhe_q_acc_ins_cov_inflation),
        "q_acc_ins_relative_eigen_floor": float(args.mhe_q_acc_ins_relative_eigen_floor),
        "clock_bias_rw_std_m_sqrt_s": 1.0e6,
    }

    def fun(x):
        weighted, _ = frozen_window_residuals(
            nodes,
            edges,
            dx_flat=x,
            doppler_sigma_mps=args.doppler_between_sigma_mps,
            doppler_max_res_norm=args.doppler_max_res_norm,
            dynamics_weight_options=dynamics_weight_options,
            include_first_node_prior=True,
            information_prior=None,
        )
        return weighted["total"]

    r, J_sparse = frozen_window_residuals_and_sparse_jacobian(
        nodes,
        edges,
        dx_flat=x0,
        doppler_sigma_mps=args.doppler_between_sigma_mps,
        doppler_max_res_norm=args.doppler_max_res_norm,
        dynamics_weight_options=dynamics_weight_options,
        include_first_node_prior=True,
        information_prior=None,
    )
    J_an = J_sparse.toarray()
    J_fd, r_fd = finite_difference_jacobian(fun, x0, steps=error_state_fd_steps(len(nodes)))
    rows = [_block_stats("total", J_an, J_fd)]
    for name, a, b in _factor_row_slices(nodes, edges, r.size, doppler_max_res_norm=args.doppler_max_res_norm):
        rows.append(_block_stats(name, J_an[a:b, :], J_fd[a:b, :]))

    os.makedirs(args.out_dir, exist_ok=True)
    out_csv = os.path.join(args.out_dir, "tc_mhe_jacobian_check.csv")
    _write_csv(out_csv, rows)
    print(f"[TC_MHE_JAC_CHECK] output={out_csv}")
    for row in rows:
        print(
            f"{row['block']}: rows={row['rows']} rel={row['rel_diff_norm']} "
            f"max_abs={row['max_abs_diff']}"
        )


if __name__ == "__main__":
    main()
