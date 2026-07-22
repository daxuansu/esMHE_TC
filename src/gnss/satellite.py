#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math

import numpy as np

from .rinex import C_LIGHT, check_gps_time, normalize_sat


GPS_MU = 3.986005e14
OMEGA_E_DOT = 7.2921151467e-5
F_REL = -4.442807633e-10


def select_ephemeris(eph_by_sat, sat, tx_tow):
    sat = normalize_sat(sat)
    candidates = eph_by_sat.get(sat, [])
    if not candidates:
        return None, np.nan
    ages = [abs(check_gps_time(tx_tow - eph.toe)) for eph in candidates]
    best_idx = int(np.argmin(ages))
    return candidates[best_idx], float(ages[best_idx])


def compute_gps_satpos(eph, tx_tow, pseudorange=None):
    a = eph.sqrt_a * eph.sqrt_a
    n0 = math.sqrt(GPS_MU / (a * a * a))
    n = n0 + eph.delta_n
    tk = check_gps_time(tx_tow - eph.toe)

    mean_anomaly = eph.m0 + n * tk
    eccentric_anomaly = mean_anomaly
    for _ in range(12):
        eccentric_anomaly = mean_anomaly + eph.ecc * math.sin(eccentric_anomaly)

    sin_e = math.sin(eccentric_anomaly)
    cos_e = math.cos(eccentric_anomaly)
    true_anomaly = math.atan2(math.sqrt(1.0 - eph.ecc * eph.ecc) * sin_e, cos_e - eph.ecc)
    phi = true_anomaly + eph.omega

    sin_2phi = math.sin(2.0 * phi)
    cos_2phi = math.cos(2.0 * phi)
    du = eph.cus * sin_2phi + eph.cuc * cos_2phi
    dr = eph.crs * sin_2phi + eph.crc * cos_2phi
    di = eph.cis * sin_2phi + eph.cic * cos_2phi

    u = phi + du
    r = a * (1.0 - eph.ecc * cos_e) + dr
    inc = eph.i0 + eph.idot * tk + di

    x_orb = r * math.cos(u)
    y_orb = r * math.sin(u)
    omega = eph.omega0 + (eph.omega_dot - OMEGA_E_DOT) * tk - OMEGA_E_DOT * eph.toe

    cos_o = math.cos(omega)
    sin_o = math.sin(omega)
    cos_i = math.cos(inc)
    sin_i = math.sin(inc)
    xyz = np.array([
        x_orb * cos_o - y_orb * cos_i * sin_o,
        x_orb * sin_o + y_orb * cos_i * cos_o,
        y_orb * sin_i,
    ], dtype=float)

    tc = check_gps_time(tx_tow - eph.toc_tow)
    clock_bias = eph.af0 + eph.af1 * tc + eph.af2 * tc * tc + F_REL * eph.ecc * eph.sqrt_a * sin_e - eph.tgd

    if pseudorange is not None and np.isfinite(pseudorange):
        theta = OMEGA_E_DOT * (pseudorange / C_LIGHT)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        xyz = np.array([
            cos_t * xyz[0] + sin_t * xyz[1],
            -sin_t * xyz[0] + cos_t * xyz[1],
            xyz[2],
        ], dtype=float)
    return xyz, clock_bias

