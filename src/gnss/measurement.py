#!/usr/bin/python3
# -*- coding: utf-8 -*-

import csv
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .rinex import C_LIGHT, load_gps_nav, load_rinex_obs
from .satellite import compute_gps_satpos, select_ephemeris


@dataclass
class TcPseudorangeObs:
    sat: str
    sys: str
    pseudorange: float
    snr: float
    sat_xyz: np.ndarray
    sat_clock_bias_s: float
    sat_clock_bias_m: float
    tx_tow: float
    eph_age_s: float
    prn: int = 0
    sat_no: int = 0
    pseudorange_raw: float = np.nan
    carrier_phase_cycle: float = np.nan
    wavelength_m: float = np.nan
    doppler_hz: float = np.nan
    elevation_deg: float = np.nan
    azimuth_deg: float = np.nan
    gogps_weight: float = 1.0
    gogps_q: float = 1.0
    sat_vel: np.ndarray = None
    iono_m: float = np.nan
    trop_m: float = np.nan
    sat_clk_drift_mps: float = np.nan
    code_bias_corr_m: float = np.nan
    visible: bool = True


@dataclass
class TcGnssMeasurement:
    week: int
    tow: float
    calendar: tuple
    observations: list
    doppler_velocity_ecef: np.ndarray = None
    doppler_clock_drift_mps: float = np.nan
    doppler_velocity_std_mps: float = np.nan
    doppler_cov: np.ndarray = None
    doppler_res_norm: float = np.nan
    doppler_used_sats: int = 0
    frontend_wls_xyz_ecef: np.ndarray = None

    @property
    def time(self):
        return self.tow

    @property
    def num_gps(self):
        return sum(1 for obs in self.observations if obs.sys in ("G", "GPS"))

    @property
    def num_bds(self):
        return sum(1 for obs in self.observations if obs.sys in ("C", "BDS", "BeiDou"))


def _float(row, key, default=np.nan):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _int(row, key, default=0):
    try:
        return int(float(row.get(key, default)))
    except (TypeError, ValueError):
        return default


def _read_csv_dicts(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _sat_label(sys_name, prn):
    label = "G" if sys_name in ("G", "GPS") else "C"
    return f"{label}{int(prn):02d}"


def build_preprocessed_tc_measurements(gnss_raw_path, doppler_path=None, systems=("G", "C"), min_visible=False):
    """Build GraphGNSSLib-style TC epochs from preprocessed CSV exports.

    The pseudorange stored in ``TcPseudorangeObs.pseudorange`` is the corrected
    value exported by the frontend: ``P_prange + sat_clk - iono - trop``.
    Therefore ``sat_clock_bias_m`` is set to zero for this data source.  Keeping
    the field avoids breaking the old GPS-only experimental EKF code.

    The reference C++ TC-GINS pipeline keeps low-elevation observations and
    handles their quality through elevation/SNR weighting.  ``visible`` is kept
    as metadata only; hard filtering is available only for explicit diagnostics.
    Observations below the physical horizon are still rejected because they are
    not valid line-of-sight GNSS measurements.
    """
    gnss_rows = _read_csv_dicts(gnss_raw_path)
    systems = set(systems or ("G", "C"))
    grouped = defaultdict(list)
    for row in gnss_rows:
        sys_name = row.get("sys", "")
        if sys_name not in systems:
            continue
        visible = bool(_int(row, "visible", 1))
        if min_visible and not visible:
            continue
        elevation = _float(row, "elevation_deg", np.nan)
        if np.isfinite(elevation) and elevation < 0.0:
            continue
        tow = round(_float(row, "tow"), 3)
        grouped[tow].append(row)

    doppler_by_tow = {}
    if doppler_path and os.path.exists(doppler_path):
        for row in _read_csv_dicts(doppler_path):
            tow = round(_float(row, "tow"), 3)
            doppler_by_tow[tow] = row

    measurements = []
    for tow, rows in sorted(grouped.items()):
        observations = []
        week = _int(rows[0], "week")
        frontend_wls_xyz = np.array([
            _float(rows[0], "receiver_x_m"),
            _float(rows[0], "receiver_y_m"),
            _float(rows[0], "receiver_z_m"),
        ], dtype=float)
        if not (np.all(np.isfinite(frontend_wls_xyz)) and np.linalg.norm(frontend_wls_xyz) > 1.0):
            frontend_wls_xyz = None
        for row in rows:
            sys_name = row.get("sys", "")
            prn = _int(row, "prn")
            sat_xyz = np.array([
                _float(row, "sat_x_m"),
                _float(row, "sat_y_m"),
                _float(row, "sat_z_m"),
            ], dtype=float)
            sat_vel = np.array([
                _float(row, "sat_vx_mps"),
                _float(row, "sat_vy_mps"),
                _float(row, "sat_vz_mps"),
            ], dtype=float)
            pr_corr = _float(row, "pseudorange_corr_m")
            if not (np.isfinite(pr_corr) and np.all(np.isfinite(sat_xyz))):
                continue
            observations.append(TcPseudorangeObs(
                sat=_sat_label(sys_name, prn),
                sys=sys_name,
                prn=prn,
                sat_no=_int(row, "sat_no"),
                pseudorange=float(pr_corr),
                pseudorange_raw=_float(row, "pseudorange_raw_m"),
                carrier_phase_cycle=_float(row, "carrier_phase_cycle"),
                wavelength_m=_float(row, "lambda_m"),
                doppler_hz=_float(row, "doppler_hz"),
                snr=_float(row, "snr_dbhz"),
                elevation_deg=_float(row, "elevation_deg"),
                azimuth_deg=_float(row, "azimuth_deg"),
                sat_xyz=sat_xyz,
                sat_vel=sat_vel,
                sat_clock_bias_s=0.0,
                sat_clock_bias_m=0.0,
                sat_clk_drift_mps=_float(row, "sat_clk_drift_mps"),
                tx_tow=float(tow),
                eph_age_s=np.nan,
                iono_m=_float(row, "iono_m"),
                trop_m=_float(row, "trop_m"),
                code_bias_corr_m=_float(row, "code_bias_corr_m"),
                gogps_weight=_float(row, "gogps_weight", 1.0),
                gogps_q=_float(row, "gogps_q", 1.0),
                visible=bool(_int(row, "visible", 1)),
            ))

        dop = doppler_by_tow.get(tow)
        doppler_velocity = None
        doppler_cov = None
        doppler_clock_drift = np.nan
        doppler_velocity_std = np.nan
        doppler_res_norm = np.nan
        doppler_used_sats = 0
        if dop is not None:
            doppler_velocity = np.array([
                _float(dop, "vx_ecef_mps"),
                _float(dop, "vy_ecef_mps"),
                _float(dop, "vz_ecef_mps"),
            ], dtype=float)
            doppler_cov = np.diag([
                _float(dop, "cov_x"),
                _float(dop, "cov_y"),
                _float(dop, "cov_z"),
            ])
            doppler_clock_drift = _float(dop, "clock_drift_mps")
            doppler_velocity_std = _float(dop, "doppler_velocity_std_mps")
            doppler_res_norm = _float(dop, "doppler_res_norm")
            if not np.isfinite(doppler_velocity_std) and np.isfinite(doppler_res_norm):
                doppler_velocity_std = min(max(float(doppler_res_norm), 0.2), 5.0)
            doppler_used_sats = _int(dop, "used_sats")

        measurements.append(TcGnssMeasurement(
            week=week,
            tow=float(tow),
            calendar=(),
            observations=observations,
            doppler_velocity_ecef=doppler_velocity,
            doppler_clock_drift_mps=doppler_clock_drift,
            doppler_velocity_std_mps=doppler_velocity_std,
            doppler_cov=doppler_cov,
            doppler_res_norm=doppler_res_norm,
            doppler_used_sats=doppler_used_sats,
            frontend_wls_xyz_ecef=frontend_wls_xyz,
        ))
    return measurements


def build_tc_measurements(obs_path, nav_path, systems=("G",), obs_code="C1C", snr_code="S1C"):
    """Build GPS-only tightly-coupled pseudorange measurements from RINEX OBS/NAV."""
    obs_types, approx_xyz, epochs = load_rinex_obs(obs_path, systems=systems, obs_codes=(obs_code, snr_code))
    eph_by_sat = load_gps_nav(nav_path)

    measurements = []
    for epoch in epochs:
        tc_obs = []
        for rinex_obs in epoch.observations:
            pseudorange = rinex_obs.obs.get(obs_code, np.nan)
            if not np.isfinite(pseudorange):
                continue
            tx_tow = epoch.tow - pseudorange / C_LIGHT
            eph, eph_age = select_ephemeris(eph_by_sat, rinex_obs.sat, tx_tow)
            if eph is None:
                continue
            sat_xyz, sat_clock_bias_s = compute_gps_satpos(eph, tx_tow, pseudorange=pseudorange)
            tc_obs.append(TcPseudorangeObs(
                sat=rinex_obs.sat,
                sys=rinex_obs.sys,
                pseudorange=float(pseudorange),
                snr=float(rinex_obs.obs.get(snr_code, np.nan)),
                sat_xyz=sat_xyz,
                sat_clock_bias_s=float(sat_clock_bias_s),
                sat_clock_bias_m=float(sat_clock_bias_s * C_LIGHT),
                tx_tow=float(tx_tow),
                eph_age_s=float(eph_age),
            ))
        measurements.append(TcGnssMeasurement(
            week=epoch.week,
            tow=epoch.tow,
            calendar=epoch.calendar,
            observations=tc_obs,
        ))
    return obs_types, approx_xyz, measurements


class TcMeasurementLoader:
    def __init__(self, obs_path, nav_path, systems=("G",), obs_code="C1C", snr_code="S1C"):
        self.obs_types, self.approx_xyz, self.measurements = build_tc_measurements(
            obs_path,
            nav_path,
            systems=systems,
            obs_code=obs_code,
            snr_code=snr_code,
        )
        self.index = 0
        self.data_ = np.asarray([[m.tow] for m in self.measurements], dtype=float)

    def next(self):
        if self.index >= len(self.measurements):
            return None
        meas = self.measurements[self.index]
        self.index += 1
        return meas

    def starttime(self):
        if len(self.measurements) == 0:
            return np.nan
        return float(self.measurements[0].tow)

    def endtime(self):
        if len(self.measurements) == 0:
            return np.nan
        return float(self.measurements[-1].tow)

    def isEof(self):
        return self.index >= len(self.measurements)


class TcPreprocessedMeasurementLoader:
    def __init__(self, gnss_raw_path, doppler_path=None, systems=("G", "C")):
        self.gnss_raw_path = gnss_raw_path
        self.doppler_path = doppler_path
        self.systems = tuple(systems)
        self.measurements = build_preprocessed_tc_measurements(
            gnss_raw_path,
            doppler_path=doppler_path,
            systems=self.systems,
        )
        self.index = 0
        self.data_ = np.asarray([[m.tow] for m in self.measurements], dtype=float)

    def next(self):
        if self.index >= len(self.measurements):
            return None
        meas = self.measurements[self.index]
        self.index += 1
        return meas

    def starttime(self):
        if len(self.measurements) == 0:
            return np.nan
        return float(self.measurements[0].tow)

    def endtime(self):
        if len(self.measurements) == 0:
            return np.nan
        return float(self.measurements[-1].tow)

    def isEof(self):
        return self.index >= len(self.measurements)


def pseudorange_prefit_values(measurement, receiver_xyz):
    """Return rho + c*dts - geometric_range values.

    The unknown receiver clock bias is a common offset in these values for one
    epoch. Removing their mean gives reference-position pseudorange residuals.
    """
    receiver_xyz = np.asarray(receiver_xyz, dtype=float).reshape(3)
    values = []
    sats = []
    for obs in measurement.observations:
        sat_xyz = np.asarray(obs.sat_xyz, dtype=float).reshape(3)
        geometric_range = float(np.linalg.norm(sat_xyz - receiver_xyz))
        if geometric_range < 1.0:
            continue
        values.append(obs.pseudorange + obs.sat_clock_bias_m - geometric_range)
        sats.append(obs.sat)
    return sats, np.asarray(values, dtype=float)


def estimate_epoch_clock_bias_m(measurement, receiver_xyz, method="mean"):
    _, values = pseudorange_prefit_values(measurement, receiver_xyz)
    if values.size == 0:
        return np.nan
    if method == "median":
        return float(np.median(values))
    return float(np.mean(values))


def reference_position_residuals(measurement, receiver_xyz, clock_bias_m=None, method="mean"):
    sats, values = pseudorange_prefit_values(measurement, receiver_xyz)
    if values.size == 0:
        return sats, np.asarray([], dtype=float), np.nan
    if clock_bias_m is None:
        clock_bias_m = estimate_epoch_clock_bias_m(measurement, receiver_xyz, method=method)
    return sats, values - clock_bias_m, float(clock_bias_m)
