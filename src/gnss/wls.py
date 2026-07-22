#!/usr/bin/python3
# -*- coding: utf-8 -*-

import numpy as np

from gnss.residual import predict_corrected_pseudorange_m


def solve_pseudorange_wls(observations, initial_xyz, max_iter=10, tol=1.0e-4):
    """Single-epoch GPS pseudorange WLS.

    State is [receiver_ecef_xyz, receiver_clock_bias_m].
    Each observation dict needs sat_xyz, pseudorange, sat_clock_bias_s.
    """
    usable = [
        obs for obs in observations
        if np.all(np.isfinite(obs["sat_xyz"])) and np.isfinite(obs["pseudorange"]) and np.isfinite(obs["sat_clock_bias_s"])
    ]
    if len(usable) < 4:
        return None

    x = np.zeros(4, dtype=float)
    x[:3] = np.asarray(initial_xyz, dtype=float).reshape(3)

    last_dx = np.full(4, np.nan)
    for iteration in range(max_iter):
        h_rows = []
        residuals = []
        weights = []
        for obs in usable:
            sat_xyz = np.asarray(obs["sat_xyz"], dtype=float).reshape(3)
            diff = sat_xyz - x[:3]
            geometric_range = float(np.linalg.norm(diff))
            if geometric_range < 1.0:
                continue

            corrected_pr = float(obs["pseudorange"]) + 299792458.0 * float(obs["sat_clock_bias_s"])
            pred = geometric_range + x[3]
            residuals.append(corrected_pr - pred)
            h_rows.append(np.array([
                -diff[0] / geometric_range,
                -diff[1] / geometric_range,
                -diff[2] / geometric_range,
                1.0,
            ], dtype=float))
            weights.append(float(obs.get("weight", 1.0)))

        if len(h_rows) < 4:
            return None
        h = np.vstack(h_rows)
        r = np.asarray(residuals, dtype=float)
        w = np.sqrt(np.asarray(weights, dtype=float))
        h_w = h * w[:, None]
        r_w = r * w

        try:
            dx = np.linalg.lstsq(h_w, r_w, rcond=None)[0]
        except np.linalg.LinAlgError:
            return None
        x += dx
        last_dx = dx
        if np.linalg.norm(dx[:3]) < tol and abs(dx[3]) < tol:
            break

    post_residuals = []
    for obs in usable:
        sat_xyz = np.asarray(obs["sat_xyz"], dtype=float).reshape(3)
        geometric_range = float(np.linalg.norm(sat_xyz - x[:3]))
        corrected_pr = float(obs["pseudorange"]) + 299792458.0 * float(obs["sat_clock_bias_s"])
        post_residuals.append(corrected_pr - (geometric_range + x[3]))

    post_residuals = np.asarray(post_residuals, dtype=float)
    return {
        "xyz": x[:3].copy(),
        "clock_bias_m": float(x[3]),
        "num_sats": len(usable),
        "iterations": iteration + 1,
        "last_dx_norm_m": float(np.linalg.norm(last_dx[:3])),
        "postfit_rms_m": float(np.sqrt(np.mean(post_residuals ** 2))),
        "postfit_max_abs_m": float(np.max(np.abs(post_residuals))),
    }


def solve_dual_clock_preprocessed_wls(measurement, initial_xyz, min_std=None, base_std=None, max_iter=10, tol=1.0e-4):
    """Solve one preprocessed GPS+BDS pseudorange epoch.

    State is [receiver_ecef_xyz, gps_clock_m, bds_clock_m].  The measurement
    pseudorange is already corrected by the frontend, so prediction is
    geometric range + Sagnac + receiver clock.

    GraphGNSSLib uses the goGPS elevation/SNR value directly as the diagonal
    WLS weight.  The old ``min_std/base_std`` arguments are accepted for
    backward CLI compatibility, but they are intentionally not used here.
    """
    usable = []
    for obs in getattr(measurement, "observations", []):
        sat_xyz = np.asarray(getattr(obs, "sat_xyz", np.full(3, np.nan)), dtype=float).reshape(3)
        pr = float(getattr(obs, "pseudorange", np.nan))
        weight = float(getattr(obs, "gogps_weight", 1.0))
        if not (np.all(np.isfinite(sat_xyz)) and np.isfinite(pr) and np.isfinite(weight) and weight > 0.0):
            continue
        sys_name = getattr(obs, "sys", "")
        if sys_name not in ("G", "GPS", "C", "BDS", "BeiDou"):
            continue
        usable.append((obs, sat_xyz, pr, weight))

    if len(usable) < 5:
        return None

    x = np.zeros(5, dtype=float)
    x[:3] = np.asarray(initial_xyz, dtype=float).reshape(3)
    last_h = None
    last_sigma = None
    last_dx = np.full(5, np.nan)

    for iteration in range(max_iter):
        h_rows = []
        residuals = []
        weights = []
        for obs, sat_xyz, pr, weight in usable:
            diff = x[:3] - sat_xyz
            rho = float(np.linalg.norm(diff))
            if rho <= 1.0:
                continue
            pred = predict_corrected_pseudorange_m(
                x[:3],
                obs,
                clock_gps_m=float(x[3]),
                clock_bds_m=float(x[4]),
            )
            if not np.isfinite(pred):
                continue
            h = np.zeros(5, dtype=float)
            h[:3] = diff / rho
            if getattr(obs, "sys", "") in ("G", "GPS"):
                h[3] = 1.0
            else:
                h[4] = 1.0
            h_rows.append(h)
            residuals.append(pr - pred)
            weights.append(weight)

        if len(h_rows) < 5:
            return None

        H = np.asarray(h_rows, dtype=float)
        y = np.asarray(residuals, dtype=float)
        sqrt_w = np.sqrt(np.maximum(np.asarray(weights, dtype=float), 1.0e-12))

        try:
            dx, *_ = np.linalg.lstsq(H * sqrt_w[:, None], y * sqrt_w, rcond=None)
        except np.linalg.LinAlgError:
            return None

        x += dx
        last_h = H
        last_sigma = sqrt_w
        last_dx = dx
        if np.linalg.norm(dx[:3]) < tol and max(abs(dx[3]), abs(dx[4])) < tol:
            break

    post = []
    for obs, _sat_xyz, pr, _weight in usable:
        pred = predict_corrected_pseudorange_m(
            x[:3],
            obs,
            clock_gps_m=float(x[3]),
            clock_bds_m=float(x[4]),
        )
        if np.isfinite(pred):
            post.append(pr - pred)
    post = np.asarray(post, dtype=float)

    cov = np.full((5, 5), np.nan)
    cond = np.nan
    if last_h is not None and last_sigma is not None:
        A = last_h * last_sigma[:, None]
        normal = A.T @ A
        try:
            cov = np.linalg.pinv(normal)
            cond = float(np.linalg.cond(normal))
        except np.linalg.LinAlgError:
            pass

    return {
        "xyz": x[:3].copy(),
        "clock_gps_m": float(x[3]),
        "clock_bds_m": float(x[4]),
        "cov": cov,
        "cov_xyz": cov[:3, :3].copy(),
        "num_sats": len(usable),
        "num_gps": sum(1 for obs, *_ in usable if getattr(obs, "sys", "") in ("G", "GPS")),
        "num_bds": sum(1 for obs, *_ in usable if getattr(obs, "sys", "") not in ("G", "GPS")),
        "iterations": iteration + 1,
        "last_dx_norm_m": float(np.linalg.norm(last_dx[:3])),
        "postfit_rms_m": float(np.sqrt(np.mean(post ** 2))) if post.size > 0 else np.nan,
        "postfit_max_abs_m": float(np.max(np.abs(post))) if post.size > 0 else np.nan,
        "normal_cond": cond,
    }


def solve_dual_clock_preprocessed_fixed_position(measurement, receiver_xyz):
    """Estimate dual receiver clocks at a frontend-provided receiver position.

    C++ TC-GINS exports an RTKLIB WLS position for each epoch.  When that
    frontend position is available, initialization should use it directly
    instead of re-solving position in Python, otherwise single-epoch WLS can
    converge to a wrong branch on difficult epochs.
    """
    receiver_xyz = np.asarray(receiver_xyz, dtype=float).reshape(3)
    if not (np.all(np.isfinite(receiver_xyz)) and np.linalg.norm(receiver_xyz) > 1.0):
        return None

    usable = []
    for obs in getattr(measurement, "observations", []):
        sat_xyz = np.asarray(getattr(obs, "sat_xyz", np.full(3, np.nan)), dtype=float).reshape(3)
        pr = float(getattr(obs, "pseudorange", np.nan))
        weight = float(getattr(obs, "gogps_weight", 1.0))
        sys_name = getattr(obs, "sys", "")
        if not (
            np.all(np.isfinite(sat_xyz))
            and np.isfinite(pr)
            and np.isfinite(weight)
            and weight > 0.0
            and sys_name in ("G", "GPS", "C", "BDS", "BeiDou")
        ):
            continue
        rho = float(np.linalg.norm(receiver_xyz - sat_xyz))
        if rho <= 1.0:
            continue
        usable.append((obs, sat_xyz, pr, weight, rho))

    if len(usable) < 5:
        return None

    clock_values = {"G": [], "C": []}
    clock_weights = {"G": [], "C": []}
    for obs, _sat_xyz, pr, weight, rho in usable:
        key = "G" if getattr(obs, "sys", "") in ("G", "GPS") else "C"
        clock_values[key].append(pr - rho)
        clock_weights[key].append(weight)

    def robust_clock(key):
        values = np.asarray(clock_values[key], dtype=float)
        if values.size == 0:
            return np.nan
        return float(np.median(values))

    clock_gps = robust_clock("G")
    clock_bds = robust_clock("C")
    if not np.isfinite(clock_gps):
        clock_gps = 0.0 if not np.isfinite(clock_bds) else clock_bds
    if not np.isfinite(clock_bds):
        clock_bds = clock_gps

    H = []
    W = []
    post = []
    for obs, sat_xyz, pr, weight, rho in usable:
        h = np.zeros(5, dtype=float)
        h[:3] = (receiver_xyz - sat_xyz) / rho
        if getattr(obs, "sys", "") in ("G", "GPS"):
            h[3] = 1.0
            clock = clock_gps
        else:
            h[4] = 1.0
            clock = clock_bds
        H.append(h)
        W.append(weight)
        post.append(pr - (rho + clock))

    H = np.asarray(H, dtype=float)
    sqrt_w = np.sqrt(np.maximum(np.asarray(W, dtype=float), 1.0e-12))
    cov = np.full((5, 5), np.nan)
    cond = np.nan
    try:
        normal = (H * sqrt_w[:, None]).T @ (H * sqrt_w[:, None])
        cov = np.linalg.pinv(normal)
        cond = float(np.linalg.cond(normal))
    except np.linalg.LinAlgError:
        pass

    post = np.asarray(post, dtype=float)
    return {
        "xyz": receiver_xyz.copy(),
        "clock_gps_m": float(clock_gps),
        "clock_bds_m": float(clock_bds),
        "cov": cov,
        "cov_xyz": cov[:3, :3].copy(),
        "num_sats": len(usable),
        "num_gps": len(clock_values["G"]),
        "num_bds": len(clock_values["C"]),
        "iterations": 0,
        "last_dx_norm_m": 0.0,
        "postfit_rms_m": float(np.sqrt(np.mean(post ** 2))) if post.size > 0 else np.nan,
        "postfit_max_abs_m": float(np.max(np.abs(post))) if post.size > 0 else np.nan,
        "normal_cond": cond,
    }
