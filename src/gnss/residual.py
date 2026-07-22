#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Pseudorange residual utilities for tightly-coupled GNSS.

The preprocessed frontend CSV stores Sagnac-rotated satellite positions and
corrected pseudorange:

    P_prange + satellite_clock - ionosphere - troposphere

so the backend prediction matches the reference TC implementation:

    geometric range + receiver clock.
"""

from __future__ import annotations

import numpy as np

from common.earth import Earth


C_LIGHT = 299792458.0
OMEGA_E = 7.2921151467e-5


def sagnac_correction_m(sat_xyz, rec_xyz):
    sat_xyz = np.asarray(sat_xyz, dtype=float).reshape(3)
    rec_xyz = np.asarray(rec_xyz, dtype=float).reshape(3)
    return OMEGA_E * (sat_xyz[0] * rec_xyz[1] - sat_xyz[1] * rec_xyz[0]) / C_LIGHT


def predict_corrected_pseudorange_m(rec_xyz, obs, clock_gps_m=0.0, clock_bds_m=0.0):
    rec_xyz = np.asarray(rec_xyz, dtype=float).reshape(3)
    sat_xyz = np.asarray(obs.sat_xyz, dtype=float).reshape(3)
    rho = float(np.linalg.norm(rec_xyz - sat_xyz))
    if rho < 1.0:
        return np.nan
    clock = float(clock_gps_m if obs.sys in ("G", "GPS") else clock_bds_m)
    return rho + clock


def pseudorange_residual_m(rec_xyz, obs, clock_gps_m=0.0, clock_bds_m=0.0, convention="meas_minus_pred"):
    pred = predict_corrected_pseudorange_m(rec_xyz, obs, clock_gps_m=clock_gps_m, clock_bds_m=clock_bds_m)
    meas = float(obs.pseudorange)
    if convention == "pred_minus_meas":
        return pred - meas
    return meas - pred


def estimate_dual_clock_bias_m(measurement, rec_xyz, method="mean"):
    """Estimate GPS/BDS receiver clocks at a fixed receiver position."""
    values = {"G": [], "C": []}
    rec_xyz = np.asarray(rec_xyz, dtype=float).reshape(3)
    for obs in measurement.observations:
        sat_xyz = np.asarray(obs.sat_xyz, dtype=float).reshape(3)
        rho = float(np.linalg.norm(rec_xyz - sat_xyz))
        if rho < 1.0:
            continue
        base = rho
        key = "G" if obs.sys in ("G", "GPS") else "C"
        values[key].append(float(obs.pseudorange) - base)

    def reduce(vals):
        arr = np.asarray(vals, dtype=float)
        if arr.size == 0:
            return np.nan
        if method == "median":
            return float(np.median(arr))
        return float(np.mean(arr))

    return reduce(values["G"]), reduce(values["C"])


def residuals_for_position(measurement, rec_xyz, clock_gps_m=None, clock_bds_m=None, estimate_clock=True, method="mean"):
    rec_xyz = np.asarray(rec_xyz, dtype=float).reshape(3)
    if estimate_clock and (clock_gps_m is None or clock_bds_m is None):
        est_gps, est_bds = estimate_dual_clock_bias_m(measurement, rec_xyz, method=method)
        if clock_gps_m is None:
            clock_gps_m = est_gps
        if clock_bds_m is None:
            clock_bds_m = est_bds
    clock_gps_m = 0.0 if clock_gps_m is None or not np.isfinite(clock_gps_m) else float(clock_gps_m)
    clock_bds_m = 0.0 if clock_bds_m is None or not np.isfinite(clock_bds_m) else float(clock_bds_m)

    rows = []
    residuals = []
    for obs in measurement.observations:
        res = pseudorange_residual_m(
            rec_xyz,
            obs,
            clock_gps_m=clock_gps_m,
            clock_bds_m=clock_bds_m,
            convention="meas_minus_pred",
        )
        if not np.isfinite(res):
            continue
        residuals.append(res)
        rows.append({
            "sat": obs.sat,
            "sys": obs.sys,
            "prn": obs.prn,
            "residual_m": float(res),
            "abs_residual_m": float(abs(res)),
            "snr_dbhz": float(obs.snr),
            "elevation_deg": float(obs.elevation_deg),
            "weight": float(obs.gogps_weight),
        })
    return np.asarray(residuals, dtype=float), rows, float(clock_gps_m), float(clock_bds_m)


def ecef_to_local_error_m(ref_blh, est_xyz):
    est_blh = Earth.ecef2blh(np.asarray(est_xyz, dtype=float).reshape(3))
    return Earth.global2local(ref_blh, est_blh)


def pseudorange_weight_std_m(obs, min_std=1.0, base_std=1.0):
    weight = float(getattr(obs, "gogps_weight", 1.0))
    if not np.isfinite(weight) or weight <= 0.0:
        return np.inf
    return max(float(min_std), float(base_std) / np.sqrt(weight))
