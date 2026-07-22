#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Shared GNSS measurement weighting utilities.

The TC-EKF and TC-MHE must use the same pseudorange uncertainty model when
they are compared on the same observation set.  Keep the C++/paper-equivalent
formula here so both estimators call the same implementation.
"""

from __future__ import annotations

import numpy as np


def pseudorange_sigma_cpp(
    obs,
    *,
    use_paper_weight: bool = True,
    use_paper_covariance: bool = True,
    pseudorange_sigma_scale: float = 1.0,
    use_cn0_elevation_weight: bool = True,
    base_pseudorange_sigma_m: float = 5.0,
    min_elevation_deg: float = 15.0,
    reference_cn0_dbhz: float = 45.0,
    min_cn0_dbhz: float = 20.0,
    max_cn0_sigma_scale: float = 10.0,
    paper_weight_f: float = 10.0,
    paper_weight_t: float = 45.0,
    paper_weight_a: float = 30.0,
    paper_weight_slope: float = 32.0,
    **_unused,
) -> float:
    """Return the pseudorange standard deviation used by TC-MHE/TC-EKF."""
    if use_paper_weight:
        elevation = float(getattr(obs, "elevation_deg", np.nan))
        if not np.isfinite(elevation):
            elevation = float(min_elevation_deg)
        elevation_rad = np.deg2rad(max(elevation, float(min_elevation_deg)))
        sin_elevation = np.sin(elevation_rad)
        snr = float(getattr(obs, "snr", np.nan))
        if not np.isfinite(snr) or snr <= 0.0:
            snr = float(reference_cn0_dbhz)
        denominator = 10.0 ** (-(snr - float(paper_weight_t)) / float(paper_weight_slope))
        low_snr_reference = 10.0 ** (-(float(paper_weight_f) - float(paper_weight_t)) / float(paper_weight_slope))
        linear_term = ((float(paper_weight_a) / low_snr_reference) - 1.0) * (
            (snr - float(paper_weight_t)) / (float(paper_weight_f) - float(paper_weight_t))
        ) + 1.0
        weight = sin_elevation * sin_elevation / max(denominator * linear_term, 1.0e-12)
        if use_paper_covariance:
            return float(np.sqrt(float(pseudorange_sigma_scale) / max(weight, 1.0e-12)))
        return float(float(base_pseudorange_sigma_m) / max(weight, 1.0e-12) * float(pseudorange_sigma_scale))

    if not use_cn0_elevation_weight:
        sigma = float(getattr(obs, "sigma", np.nan))
        if not np.isfinite(sigma) or sigma <= 0.0:
            sigma = float(base_pseudorange_sigma_m)
        return float(sigma * float(pseudorange_sigma_scale))

    elevation = float(getattr(obs, "elevation_deg", np.nan))
    if not np.isfinite(elevation):
        elevation = float(min_elevation_deg)
    elevation_rad = np.deg2rad(max(elevation, float(min_elevation_deg)))
    elevation_scale = 1.0 / max(np.sin(elevation_rad), 0.1)
    cn0 = float(getattr(obs, "snr", np.nan))
    if not np.isfinite(cn0) or cn0 <= 0.0:
        cn0 = float(reference_cn0_dbhz)
    cn0_scale = 10.0 ** (max(0.0, float(reference_cn0_dbhz) - cn0) / 20.0)
    cn0_scale = min(max(cn0_scale, 1.0), float(max_cn0_sigma_scale))
    if cn0 < float(min_cn0_dbhz):
        cn0_scale = float(max_cn0_sigma_scale)
    return float(float(base_pseudorange_sigma_m) * elevation_scale * cn0_scale * float(pseudorange_sigma_scale))


def adaptive_pseudorange_sigma_cpp(
    base_sigma: float,
    residual_m: float,
    *,
    use_residual_adaptive_weight: bool = True,
    residual_adaptive_threshold_sigma: float = 3.0,
    **_unused,
) -> float:
    """C++ TC-GINS residual-adaptive pseudorange sigma.

    The reference implementation first computes the normal observation sigma,
    then inflates it only when the pre-fit residual is larger than the
    configured normalized threshold.
    """
    sigma = max(float(base_sigma), 1.0e-6)
    threshold = float(residual_adaptive_threshold_sigma)
    if (not bool(use_residual_adaptive_weight)) or threshold <= 0.0:
        return sigma
    residual = float(residual_m)
    if not np.isfinite(residual):
        return sigma
    normalized = abs(residual) / sigma
    if normalized <= threshold:
        return sigma
    return float(sigma * np.sqrt(normalized / threshold))


def adaptive_pseudorange_jacobian_scale_cpp(
    base_sigma: float,
    residual_m: float,
    *,
    use_residual_adaptive_weight: bool = True,
    residual_adaptive_threshold_sigma: float = 3.0,
    **_unused,
) -> float:
    """C++ TC-MHE linearization scale for a pseudorange residual row."""
    sigma = adaptive_pseudorange_sigma_cpp(
        base_sigma,
        residual_m,
        use_residual_adaptive_weight=use_residual_adaptive_weight,
        residual_adaptive_threshold_sigma=residual_adaptive_threshold_sigma,
    )
    scale = 1.0 / max(sigma, 1.0e-6)
    base = max(float(base_sigma), 1.0e-6)
    threshold = float(residual_adaptive_threshold_sigma)
    if bool(use_residual_adaptive_weight) and threshold > 0.0:
        residual = float(residual_m)
        if np.isfinite(residual) and abs(residual) / base > threshold:
            scale = 0.5 / max(sigma, 1.0e-6)
    return float(scale)
