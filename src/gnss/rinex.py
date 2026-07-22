#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np


GPS_EPOCH = datetime(1980, 1, 6)
GPS_WEEK_SECONDS = 604800.0
C_LIGHT = 299792458.0


@dataclass
class RinexObservation:
    sat: str
    sys: str
    obs: dict


@dataclass
class RinexEpoch:
    calendar: tuple
    week: int
    tow: float
    flag: int
    observations: list


@dataclass
class GpsEphemeris:
    sat: str
    toc_week: int
    toc_tow: float
    af0: float
    af1: float
    af2: float
    iode: float
    crs: float
    delta_n: float
    m0: float
    cuc: float
    ecc: float
    cus: float
    sqrt_a: float
    toe: float
    cic: float
    omega0: float
    cis: float
    i0: float
    crc: float
    omega: float
    omega_dot: float
    idot: float
    gps_week: int
    tgd: float


def normalize_sat(sat):
    sat = sat.strip().replace(" ", "")
    if not sat:
        return sat
    return f"{sat[0]}{int(sat[1:]):02d}"


def parse_rinex_float(text):
    return float(text.replace("D", "E").replace("d", "E"))


def calendar_to_gps_week_tow(calendar):
    year, month, day, hour, minute, second = calendar
    sec_int = int(math.floor(second))
    usec = int(round((second - sec_int) * 1e6))
    dt = datetime(year, month, day, hour, minute, sec_int) + timedelta(microseconds=usec)
    delta = dt - GPS_EPOCH
    total = delta.days * 86400.0 + delta.seconds + delta.microseconds * 1e-6
    week = int(math.floor(total / GPS_WEEK_SECONDS))
    tow = total - week * GPS_WEEK_SECONDS
    return week, tow


def check_gps_time(dt):
    if dt > 302400.0:
        dt -= GPS_WEEK_SECONDS
    elif dt < -302400.0:
        dt += GPS_WEEK_SECONDS
    return dt


def _parse_obs_types(lines):
    obs_types = {}
    approx_xyz = None
    for line in lines:
        label = line[60:].strip() if len(line) >= 60 else ""
        if label == "APPROX POSITION XYZ":
            vals = np.fromstring(line[:60], sep=" ")
            if vals.size >= 3:
                approx_xyz = vals[:3].astype(float)
        if label == "SYS / # / OBS TYPES":
            sys = line[0]
            count = int(line[3:6])
            types = line[7:60].split()
            obs_types[sys] = types[:count]
        if label == "END OF HEADER":
            break
    return obs_types, approx_xyz


def load_rinex_obs(path, systems=("G",), obs_codes=("C1C", "S1C")):
    systems = set(systems) if systems is not None else None
    obs_codes = set(obs_codes) if obs_codes is not None else None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    header_end = 0
    for idx, line in enumerate(lines):
        if "END OF HEADER" in line:
            header_end = idx + 1
            break
    obs_types, approx_xyz = _parse_obs_types(lines[:header_end])

    epochs = []
    idx = header_end
    while idx < len(lines):
        line = lines[idx]
        if not line.startswith(">"):
            idx += 1
            continue
        parts = line[1:].split()
        if len(parts) < 8:
            idx += 1
            continue
        year, month, day = [int(parts[i]) for i in range(3)]
        hour, minute = [int(parts[i]) for i in range(3, 5)]
        second = float(parts[5])
        flag = int(parts[6])
        nsat = int(parts[7])
        calendar = (year, month, day, hour, minute, second)
        week, tow = calendar_to_gps_week_tow(calendar)

        observations = []
        idx += 1
        for _ in range(nsat):
            if idx >= len(lines):
                break
            sat_line = lines[idx].rstrip("\n")
            sat = normalize_sat(sat_line[:3])
            sys = sat[0] if sat else ""
            types = obs_types.get(sys, [])
            payload = sat_line[3:]
            obs = {}
            for obs_idx, obs_type in enumerate(types):
                if obs_codes is not None and obs_type not in obs_codes:
                    continue
                field = payload[obs_idx * 16:(obs_idx + 1) * 16]
                val_text = field[:14].strip()
                try:
                    value = float(val_text) if val_text else np.nan
                except ValueError:
                    value = np.nan
                obs[obs_type] = value
            if (systems is None or sys in systems) and obs:
                observations.append(RinexObservation(sat=sat, sys=sys, obs=obs))
            idx += 1
        epochs.append(RinexEpoch(calendar=calendar, week=week, tow=tow, flag=flag, observations=observations))
    return obs_types, approx_xyz, epochs


def _parse_nav_values(line, start_col=4, count=4):
    values = []
    for idx in range(count):
        field = line[start_col + idx * 19:start_col + (idx + 1) * 19].strip()
        if field:
            values.append(parse_rinex_float(field))
    return values


def load_gps_nav(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    idx = 0
    while idx < len(lines) and "END OF HEADER" not in lines[idx]:
        idx += 1
    idx += 1

    eph_by_sat = {}
    while idx < len(lines):
        line0 = lines[idx].rstrip("\n")
        if not line0.strip():
            idx += 1
            continue
        sat = normalize_sat(line0[:3])
        if not sat.startswith("G"):
            idx += 1
            continue
        block = [line0]
        for j in range(1, 8):
            if idx + j < len(lines):
                block.append(lines[idx + j].rstrip("\n"))
        if len(block) < 8:
            break

        date_parts = block[0][:23].split()
        year, month, day, hour, minute = [int(date_parts[i]) for i in range(1, 6)]
        second = float(date_parts[6])
        toc_week, toc_tow = calendar_to_gps_week_tow((year, month, day, hour, minute, second))
        af0, af1, af2 = _parse_nav_values(block[0], start_col=23, count=3)

        vals = []
        for row in block[1:]:
            vals.extend(_parse_nav_values(row, start_col=4, count=4))
        if len(vals) < 23:
            idx += 8
            continue

        eph = GpsEphemeris(
            sat=sat,
            toc_week=toc_week,
            toc_tow=toc_tow,
            af0=af0,
            af1=af1,
            af2=af2,
            iode=vals[0],
            crs=vals[1],
            delta_n=vals[2],
            m0=vals[3],
            cuc=vals[4],
            ecc=vals[5],
            cus=vals[6],
            sqrt_a=vals[7],
            toe=vals[8],
            cic=vals[9],
            omega0=vals[10],
            cis=vals[11],
            i0=vals[12],
            crc=vals[13],
            omega=vals[14],
            omega_dot=vals[15],
            idot=vals[16],
            gps_week=int(round(vals[18])),
            tgd=vals[22],
        )
        eph_by_sat.setdefault(sat, []).append(eph)
        idx += 8

    for sat in eph_by_sat:
        eph_by_sat[sat].sort(key=lambda e: e.toe)
    return eph_by_sat
