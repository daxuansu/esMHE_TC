#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""GNSS observation quality-control utilities shared by TC-KF and TC-MHE."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from gnss.residual import predict_corrected_pseudorange_m
from gnss.wls import solve_dual_clock_preprocessed_wls


def postfit_residual_by_sat(measurement, solution: dict) -> dict[str, float]:
    """Return single-epoch WLS post-fit residuals keyed by satellite label."""
    xyz = np.asarray(solution["xyz"], dtype=float).reshape(3)
    rows: dict[str, float] = {}
    for obs in getattr(measurement, "observations", []):
        pred = predict_corrected_pseudorange_m(
            xyz,
            obs,
            clock_gps_m=float(solution["clock_gps_m"]),
            clock_bds_m=float(solution["clock_bds_m"]),
        )
        meas = float(getattr(obs, "pseudorange", np.nan))
        if np.isfinite(pred) and np.isfinite(meas):
            rows[getattr(obs, "sat", "")] = meas - pred
    return rows


def apply_gnss_quality_control(
    measurements,
    *,
    initial_xyz,
    min_elevation_deg: float = 0.0,
    postfit_reject_m: float = 0.0,
    qc_iterations: int = 2,
    min_observations: int = 5,
):
    """Filter GNSS observations without using truth or estimator output.

    The post-fit test is a frontend consistency check: solve a single-epoch WLS
    with the current observation set, then remove observations whose post-fit
    pseudorange residual exceeds ``postfit_reject_m``.  The WLS seed is only
    propagated through time to keep the frontend numerically stable.
    """
    raw_count = sum(len(getattr(m, "observations", [])) for m in measurements)
    if float(min_elevation_deg) <= 0.0 and float(postfit_reject_m) <= 0.0:
        return list(measurements), {
            "enabled": False,
            "raw": raw_count,
            "kept": raw_count,
            "removed": 0,
            "elevation_removed": 0,
            "residual_removed": 0,
            "failed_wls": 0,
        }

    qc_measurements = []
    seed = np.asarray(initial_xyz, dtype=float).reshape(3).copy()
    kept_count = 0
    residual_removed = 0
    elevation_removed = 0
    failed_wls = 0

    for meas in measurements:
        obs = []
        for one in list(getattr(meas, "observations", [])):
            elev = float(getattr(one, "elevation_deg", np.nan))
            if np.isfinite(elev) and elev < float(min_elevation_deg):
                elevation_removed += 1
                continue
            obs.append(one)

        if float(postfit_reject_m) > 0.0 and len(obs) >= int(min_observations):
            for _ in range(max(1, int(qc_iterations))):
                trial = replace(meas, observations=list(obs))
                sol = solve_dual_clock_preprocessed_wls(trial, seed)
                if sol is None:
                    failed_wls += 1
                    break
                residuals = postfit_residual_by_sat(trial, sol)
                next_obs = [
                    one
                    for one in obs
                    if abs(float(residuals.get(getattr(one, "sat", ""), 0.0))) <= float(postfit_reject_m)
                ]
                if len(next_obs) < int(min_observations) or len(next_obs) == len(obs):
                    seed = np.asarray(sol["xyz"], dtype=float).reshape(3)
                    break
                residual_removed += len(obs) - len(next_obs)
                obs = next_obs

        kept_count += len(obs)
        qc_measurements.append(replace(meas, observations=list(obs)))

    return qc_measurements, {
        "enabled": True,
        "raw": raw_count,
        "kept": kept_count,
        "removed": raw_count - kept_count,
        "elevation_removed": elevation_removed,
        "residual_removed": residual_removed,
        "failed_wls": failed_wls,
    }
