"""Export RTKLIB-preprocessed GNSS measurements through pyrtklib.

This script replaces the earlier ROS/catkin preprocessing route for the
tightly-coupled branch.  It reads RINEX observations and broadcast ephemeris
with pyrtklib, then exports the per-satellite quantities consumed by the TC
GNSS factors:

* corrected pseudorange: raw pseudorange + satellite clock - iono - tropo
* satellite ECEF position/velocity and clock/drift
* elevation/azimuth/SNR for elevation/SNR weighting
* per-epoch Doppler-derived receiver velocity estimate

Run it with a Python interpreter that can import pyrtklib.  On this Windows
machine the installed wheel is currently available through ``py -3.12``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

try:
    import pyrtklib as rtklib
except ImportError as exc:  # pragma: no cover - user-facing environment guard
    raise SystemExit(
        "pyrtklib is not importable by this Python interpreter.\n"
        f"python={sys.executable}\n"
        "Try running this exporter with: py -3.12 scripts/export_pyrtklib_preprocessed_gnss.py"
    ) from exc


PROJECT_DIR = Path(__file__).resolve().parents[1]


def _arr_to_str(arr, limit: int = 128) -> str:
    chars = []
    for idx in range(limit):
        try:
            value = arr[idx]
        except Exception:
            break
        if value in (0, "\x00", b"\x00"):
            break
        if isinstance(value, bytes):
            chars.append(value.decode(errors="ignore"))
        else:
            chars.append(str(value))
    return "".join(chars)


def _rtk_time_to_week_tow(time):
    week = rtklib.Arr1Dint(1)
    tow = float(rtklib.time2gpst(time, week))
    return int(week[0]), tow


def _sat_sys_prn(sat: int):
    prn = rtklib.Arr1Dint(1)
    sys_id = int(rtklib.satsys(int(sat), prn))
    if sys_id == rtklib.SYS_GPS:
        sys_name = "G"
    elif sys_id == rtklib.SYS_CMP:
        sys_name = "C"
    else:
        sys_name = str(sys_id)
    return sys_id, sys_name, int(prn[0])


def _select_system(sys_id: int, systems: set[str]) -> bool:
    if sys_id == rtklib.SYS_GPS:
        return "G" in systems or "GPS" in systems
    if sys_id == rtklib.SYS_CMP:
        return "C" in systems or "BDS" in systems or "BEIDOU" in systems
    return False


def _ecef_from_blh_deg(lat_deg: float, lon_deg: float, h_m: float) -> np.ndarray:
    pos = rtklib.Arr1Ddouble(3)
    pos[0] = math.radians(float(lat_deg))
    pos[1] = math.radians(float(lon_deg))
    pos[2] = float(h_m)
    rr = rtklib.Arr1Ddouble(3)
    rtklib.pos2ecef(pos, rr)
    return np.array([rr[0], rr[1], rr[2]], dtype=float)


def _load_reference_initial_ecef(path: Path | None) -> np.ndarray | None:
    if path is None or not path.exists():
        return None
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                return _ecef_from_blh_deg(
                    float(row["Latitude (deg)"]),
                    float(row["Longitude (deg)"]),
                    float(row["Altitude (m)"]),
                )
            except (KeyError, TypeError, ValueError):
                continue
    return None


def _load_reference_tow_bounds(path: Path | None) -> tuple[float, float] | None:
    if path is None or not path.exists():
        return None
    values: list[float] = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tow_text = None
            for key in row:
                if "tow" in key.lower():
                    tow_text = row.get(key)
                    break
            if tow_text is None:
                continue
            try:
                tow = float(str(tow_text).strip())
            except (TypeError, ValueError):
                continue
            if np.isfinite(tow):
                values.append(tow)
    if not values:
        return None
    return min(values), max(values)


def _ecef_to_pos(rr_xyz: np.ndarray):
    rr = rtklib.Arr1Ddouble(3)
    for i in range(3):
        rr[i] = float(rr_xyz[i])
    pos = rtklib.Arr1Ddouble(3)
    rtklib.ecef2pos(rr, pos)
    return pos


def _sagnac_m(sat_xyz: np.ndarray, rec_xyz: np.ndarray) -> float:
    return rtklib.OMGE * (sat_xyz[0] * rec_xyz[1] - sat_xyz[1] * rec_xyz[0]) / rtklib.CLIGHT


def _rotate_satellite_for_earth_rotation(sat_xyz: np.ndarray, signal_travel_time_s: float) -> np.ndarray:
    """Rotate satellite ECEF coordinates during signal flight time.

    The TC backend expects the exported satellite coordinates to already
    include the Sagnac rotation, matching the reference preprocessing chain.
    """
    sat_xyz = np.asarray(sat_xyz, dtype=float).reshape(3)
    angle = rtklib.OMGE * float(signal_travel_time_s)
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    x, y, z = sat_xyz
    return np.array(
        [
            cos_angle * x + sin_angle * y,
            -sin_angle * x + cos_angle * y,
            z,
        ],
        dtype=float,
    )


def _gettgd_m(sat: int, nav) -> float:
    for idx in range(int(nav.n)):
        eph = nav.eph[idx]
        if int(eph.sat) == int(sat):
            return float(rtklib.CLIGHT * eph.tgd[0])
    return 0.0


def _nominal_l1_l2_freqs(sys_id: int, sat: int, nav, code0: int) -> tuple[float, float]:
    f1 = float(rtklib.sat2freq(int(sat), int(code0), nav))
    if f1 <= 0.0:
        f1 = rtklib.FREQ1_CMP if sys_id == rtklib.SYS_CMP else rtklib.FREQ1
    if sys_id == rtklib.SYS_CMP:
        return f1, float(rtklib.FREQ2_CMP)
    return f1, float(rtklib.FREQ2)


def _rtklib_prange_single_frequency(obsd, nav, sys_id: int) -> tuple[float, float]:
    """Replicate RTKLIB pntpos.cpp::prange() for the single-frequency branch.

    GraphGNSSLib exports ``P + sat_clk - iono - tropo`` where ``P`` is this
    RTKLIB code-bias-corrected pseudorange, not necessarily raw ``P[0]``.
    """
    raw_p1 = float(obsd.P[0])
    if raw_p1 == 0.0 or not np.isfinite(raw_p1):
        return 0.0, 0.0

    f1, f2 = _nominal_l1_l2_freqs(sys_id, int(obsd.sat), nav, int(obsd.code[0]))
    if f1 <= 0.0 or f2 <= 0.0:
        return 0.0, 0.0
    lam1 = rtklib.CLIGHT / f1
    lam2 = rtklib.CLIGHT / f2
    gamma = (lam2 * lam2) / (lam1 * lam1)
    if abs(1.0 - gamma) < 1.0e-12:
        return 0.0, 0.0

    p1_p2 = float(nav.cbias[int(obsd.sat) - 1, 0])
    p1_c1 = float(nav.cbias[int(obsd.sat) - 1, 1])

    if p1_p2 == 0.0 and sys_id in (rtklib.SYS_GPS, rtklib.SYS_GAL, rtklib.SYS_QZS):
        p1_p2 = (1.0 - gamma) * _gettgd_m(int(obsd.sat), nav)

    p1 = raw_p1
    if int(obsd.code[0]) == rtklib.CODE_L1C:
        p1 += p1_c1
    pc = p1 - p1_p2 / (1.0 - gamma)
    return float(pc), float(p1_p2 / (1.0 - gamma))


def _scale_iono_l1_to_obscode(iono_m: float, sys_id: int, sat: int, code0: int, nav) -> float:
    f1, _ = _nominal_l1_l2_freqs(sys_id, sat, nav, code0)
    lam_code = rtklib.CLIGHT / f1 if f1 > 0.0 else rtklib.CLIGHT / rtklib.FREQ1
    lam_l1 = rtklib.CLIGHT / rtklib.FREQ1
    return float(iono_m * (lam_code / lam_l1) ** 2)


def _official_gogps_weight(snr_dbhz: float, elevation_deg: float) -> tuple[float, float]:
    """GraphGNSSLib gnss_tools.h::cofactorMatrixCal_WLS().

    The returned ``weight`` is exactly ``1 / q_R`` in the original code.  The
    second value is ``q_R`` for diagnostics.
    """
    snr_1 = 50.0
    snr_a = 30.0
    snr_A = 30.0
    snr_0 = 10.0
    sin_el = math.sin(math.radians(float(elevation_deg)))
    if abs(sin_el) < 1.0e-12:
        return 0.0, float("inf")
    q_1 = 1.0 / (sin_el * sin_el)
    q_2 = math.pow(10.0, -((float(snr_dbhz) - snr_1) / snr_a))
    q_3 = (((snr_A / math.pow(10.0, -((snr_0 - snr_1) / snr_a))) - 1.0) / (snr_0 - snr_1)) * (
        float(snr_dbhz) - snr_1
    ) + 1.0
    q = q_1 * q_2 * q_3
    if q <= 0.0 or not np.isfinite(q):
        return 0.0, q
    return float(1.0 / q), float(q)


def _rtklib_sat_state(time, obsd, nav, ephopt: int):
    rs = rtklib.Arr1Ddouble(6)
    dts = rtklib.Arr1Ddouble(2)
    vare = rtklib.Arr1Ddouble(1)
    svh = rtklib.Arr1Dint(1)
    rtklib.satposs(time, obsd, 1, nav, ephopt, rs, dts, vare, svh)
    sat_xyz = np.array([rs[0], rs[1], rs[2]], dtype=float)
    sat_vel = np.array([rs[3], rs[4], rs[5]], dtype=float)
    return sat_xyz, sat_vel, float(dts[0]), float(dts[1]), float(vare[0]), int(svh[0])


def _line_of_sight_and_azel(rec_xyz: np.ndarray, sat_xyz: np.ndarray):
    rr = rtklib.Arr1Ddouble(3)
    rs = rtklib.Arr1Ddouble(6)
    for i in range(3):
        rr[i] = float(rec_xyz[i])
        rs[i] = float(sat_xyz[i])
    e = rtklib.Arr1Ddouble(3)
    dist = float(rtklib.geodist(rs, rr, e))
    pos = _ecef_to_pos(rec_xyz)
    azel = rtklib.Arr1Ddouble(2)
    rtklib.satazel(pos, e, azel)
    los = np.array([e[0], e[1], e[2]], dtype=float)
    return dist, los, float(azel[0]), float(azel[1]), pos, azel


def _ecef_los_from_azel(pos, az: float, el: float) -> np.ndarray:
    """Replicate RTKLIB resdop() az/el -> ECEF line-of-sight conversion."""
    lat = float(pos[0])
    lon = float(pos[1])
    sinp = math.sin(lat)
    cosp = math.cos(lat)
    sinl = math.sin(lon)
    cosl = math.cos(lon)
    # Rows are E/N/U axes in ECEF, same convention as RTKLIB xyz2enu().
    e_mat = np.array(
        [
            [-sinl, cosl, 0.0],
            [-sinp * cosl, -sinp * sinl, cosp],
            [cosp * cosl, cosp * sinl, sinp],
        ],
        dtype=float,
    )
    cosel = math.cos(float(el))
    a_enu = np.array(
        [math.sin(float(az)) * cosel, math.cos(float(az)) * cosel, math.sin(float(el))],
        dtype=float,
    )
    return e_mat.T @ a_enu


def _iono_tropo(time, nav, sat: int, pos, azel, ionoopt: int, tropopt: int):
    iono = rtklib.Arr1Ddouble(1)
    iono_var = rtklib.Arr1Ddouble(1)
    trop = rtklib.Arr1Ddouble(1)
    trop_var = rtklib.Arr1Ddouble(1)
    ri = rtklib.ionocorr(time, nav, int(sat), pos, azel, ionoopt, iono, iono_var)
    rt = rtklib.tropcorr(time, nav, pos, azel, tropopt, trop, trop_var)
    if not ri:
        iono[0] = 0.0
    if not rt:
        trop[0] = 0.0
    return float(iono[0]), float(trop[0]), float(iono_var[0]), float(trop_var[0])


def _rtklib_pntpos_epoch(obs, start: int, end: int, nav, opt):
    """Run RTKLIB pntpos() for one epoch and return sol.rr plus per-observation azel.

    GraphGNSSLib exports its pseudorange factors inside the modified RTKLIB
    pntpos.cpp after estpos() has filled ``sol->rr`` and ``azel_``.  This helper
    gives the Python exporter the same receiver-position and az/el source.
    """
    n = int(end - start)
    if n <= 0:
        return None

    sol = rtklib.sol_t()
    azel = rtklib.Arr1Ddouble(2 * n)
    ssat = rtklib.Arr1Dssat_t(rtklib.MAXSAT)
    msg = rtklib.Arr1Dchar(128)
    try:
        stat = int(rtklib.pntpos(obs.data[start], n, nav, opt, sol, azel, ssat[0], msg))
    except Exception:
        return None

    rr = np.array([float(sol.rr[0]), float(sol.rr[1]), float(sol.rr[2])], dtype=float)
    if not (np.all(np.isfinite(rr)) and np.linalg.norm(rr) > 1.0):
        return None
    azel_pairs = [(float(azel[2 * i]), float(azel[2 * i + 1])) for i in range(n)]
    vel = np.array([float(sol.rr[3]), float(sol.rr[4]), float(sol.rr[5])], dtype=float)
    return {
        "stat": stat,
        "rr": rr,
        "vel": vel,
        "azel": azel_pairs,
        "msg": _arr_to_str(msg),
    }


def _epoch_groups(obs):
    i = 0
    while i < obs.n:
        start = i
        t0 = obs.data[i].time
        i += 1
        while i < obs.n and abs(rtklib.timediff(obs.data[i].time, t0)) < rtklib.DTTOL:
            i += 1
        yield start, i


def _wls_receiver_state(candidates, initial_xyz: np.ndarray, max_iter: int = 8):
    """Solve receiver ECEF and GPS/BDS clock biases in meters."""
    if len(candidates) < 4:
        return initial_xyz.copy(), np.zeros(2), False
    x = np.zeros(5, dtype=float)
    x[:3] = initial_xyz
    ok = False
    for _ in range(max_iter):
        rows = []
        rhs = []
        for item in candidates:
            sat_xyz = item["sat_xyz"]
            pr_corr = item["prange_pc"] + item["sat_clk_m"]
            diff = x[:3] - sat_xyz
            rho = float(np.linalg.norm(diff))
            if rho < 1.0:
                continue
            pred = rho
            if item["sys"] == "G":
                pred -= x[3]
                clk_col = [0.0, -1.0]
            elif item["sys"] == "C":
                pred -= x[4]
                clk_col = [-1.0, 0.0]
            else:
                continue
            residual = pred - pr_corr
            h = np.zeros(5, dtype=float)
            h[:3] = diff / rho
            if item["sys"] == "G":
                h[3] = -1.0
            else:
                h[4] = -1.0
            rows.append(h)
            rhs.append(-residual)
        if len(rows) < 4:
            break
        H = np.vstack(rows)
        y = np.asarray(rhs, dtype=float)
        try:
            dx, *_ = np.linalg.lstsq(H, y, rcond=None)
        except np.linalg.LinAlgError:
            break
        x += dx
        ok = True
        if float(np.linalg.norm(dx[:3])) < 1.0e-4:
            break
    return x[:3].copy(), x[3:5].copy(), ok


def _doppler_velocity_ls(rows, rec_xyz: np.ndarray):
    """Replicate RTKLIB pntpos.cpp::estvel()/resdop()."""
    if len(rows) < 4:
        return None
    pos = _ecef_to_pos(rec_xyz)
    x = np.zeros(4, dtype=float)  # vx, vy, vz, receiver clock drift (m/s)
    last_residual = None
    last_h = None
    for _ in range(10):
        h_rows = []
        residuals = []
        for row in rows:
            doppler_hz = row.get("doppler_hz")
            if doppler_hz is None or not np.isfinite(doppler_hz) or abs(doppler_hz) < 1.0e-12:
                continue
            lam = float(row.get("lambda_m", float("nan")))
            if not np.isfinite(lam) or lam <= 0.0:
                continue
            sat_vel = np.asarray(row["sat_vel"], dtype=float)
            if np.linalg.norm(sat_vel) <= 0.0:
                continue
            az = float(row["az_rad"])
            el = float(row["el_rad"])
            e = _ecef_los_from_azel(pos, az, el)
            vs = sat_vel - x[:3]
            sat_xyz = np.asarray(row["sat_xyz"], dtype=float)
            rate = float(np.dot(vs, e))
            rate += rtklib.OMGE / rtklib.CLIGHT * (
                sat_vel[1] * rec_xyz[0]
                + sat_xyz[1] * x[0]
                - sat_vel[0] * rec_xyz[1]
                - sat_xyz[0] * x[1]
            )
            residual = -lam * float(doppler_hz) - (rate + x[3] - float(row["sat_clk_drift_mps"]))
            h_rows.append([-e[0], -e[1], -e[2], 1.0])
            residuals.append(residual)
        if len(h_rows) < 4:
            return None
        Hm = np.asarray(h_rows, dtype=float)
        vm = np.asarray(residuals, dtype=float)
        try:
            dx, *_ = np.linalg.lstsq(Hm, vm, rcond=None)
        except np.linalg.LinAlgError:
            return None
        x += dx
        last_residual = vm
        last_h = Hm
        if float(np.linalg.norm(dx)) < 1.0e-6:
            break
    res_norm = float(np.linalg.norm(last_residual)) if last_residual is not None else float("nan")
    return x[:3].copy(), float(x[3]), res_norm, int(len(last_residual) if last_residual is not None else 0)


def _official_pseudorange_covariance(rows, rec_xyz: np.ndarray) -> np.ndarray:
    """Replicate gnss_tools.h::getCovarianceMatrix() state covariance core."""
    if len(rows) <= 5:
        return np.eye(5, dtype=float)
    H = []
    W = []
    for row in rows:
        sat_xyz = np.asarray(row["sat_xyz"], dtype=float)
        diff = rec_xyz - sat_xyz
        rho = float(np.linalg.norm(diff))
        if rho <= 1.0:
            continue
        h = np.zeros(5, dtype=float)
        # Equivalent to -(rs - rr) / dGeoDistance in GraphGNSSLib.
        h[:3] = diff / rho
        if row["sys"] == "G":
            h[3] = 1.0
        else:
            h[4] = 1.0
        H.append(h)
        W.append(float(row.get("gogps_weight", 1.0)))
    if len(H) <= 5:
        return np.eye(5, dtype=float)
    Hm = np.asarray(H, dtype=float)
    Wm = np.diag(np.asarray(W, dtype=float))
    try:
        return np.linalg.pinv(Hm.T @ Wm @ Hm)
    except np.linalg.LinAlgError:
        return np.eye(5, dtype=float)


def _read_rinex(obs_path: Path, nav_paths: list[Path]):
    obs = rtklib.obs_t()
    nav = rtklib.nav_t()
    sta = rtklib.sta_t()
    ts = rtklib.gtime_t()
    te = rtklib.gtime_t()
    for path in [obs_path, *nav_paths]:
        if not path.exists():
            raise FileNotFoundError(path)
        ret = rtklib.readrnxt(str(path), 1, ts, te, 0.0, "", obs, nav, sta)
        if ret <= 0:
            raise RuntimeError(f"RTKLIB failed to read {path}")
    rtklib.sortobs(obs)
    rtklib.uniqnav(nav)
    return obs, nav, sta


def export_preprocessed(args):
    systems = {item.upper() for item in args.systems}
    obs_path = Path(args.obs).resolve()
    nav_paths = [Path(p).resolve() for p in args.nav]
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    obs, nav, sta = _read_rinex(obs_path, nav_paths)
    reference_path = Path(args.reference_csv).resolve() if args.reference_csv else None
    initial_xyz = _load_reference_initial_ecef(reference_path)
    reference_tow_bounds = _load_reference_tow_bounds(reference_path)
    if initial_xyz is None and any(abs(sta.pos[i]) > 1.0 for i in range(3)):
        initial_xyz = np.array([sta.pos[0], sta.pos[1], sta.pos[2]], dtype=float)
    if initial_xyz is None:
        initial_xyz = _ecef_from_blh_deg(args.init_blh[0], args.init_blh[1], args.init_blh[2])

    opt = rtklib.prcopt_default
    opt.mode = rtklib.PMODE_SINGLE
    opt.navsys = 0
    if "G" in systems or "GPS" in systems:
        opt.navsys |= rtklib.SYS_GPS
    if "C" in systems or "BDS" in systems or "BEIDOU" in systems:
        opt.navsys |= rtklib.SYS_CMP
    opt.sateph = rtklib.EPHOPT_BRDC
    opt.ionoopt = rtklib.IONOOPT_BRDC
    opt.tropopt = rtklib.TROPOPT_SAAS
    opt.elmin = math.radians(args.min_elevation_deg)

    raw_csv = out_dir / "gnss_raw.csv"
    doppler_csv = out_dir / "doppler_velocity.csv"

    raw_fields = [
        "week",
        "tow",
        "sys",
        "prn",
        "sat_no",
        "total_sv",
        "pseudorange_corr_m",
        "pseudorange_raw_m",
        "carrier_phase_cycle",
        "lambda_m",
        "doppler_hz",
        "snr_dbhz",
        "elevation_deg",
        "azimuth_deg",
        "iono_m",
        "trop_m",
        "iono_var",
        "trop_var",
        "sat_clk_m",
        "sat_clk_drift_mps",
        "sat_x_m",
        "sat_y_m",
        "sat_z_m",
        "sat_vx_mps",
        "sat_vy_mps",
        "sat_vz_mps",
        "receiver_x_m",
        "receiver_y_m",
        "receiver_z_m",
        "code_bias_corr_m",
        "gogps_weight",
        "gogps_q",
        "visible",
    ]
    doppler_fields = [
        "week",
        "tow",
        "vx_ecef_mps",
        "vy_ecef_mps",
        "vz_ecef_mps",
        "clock_drift_mps",
        "cov_x",
        "cov_y",
        "cov_z",
        "doppler_res_norm",
        "used_sats",
        "doppler_velocity_std_mps",
    ]

    counters = Counter()
    rec_xyz = initial_xyz.copy()
    with open(raw_csv, "w", newline="") as raw_f, open(doppler_csv, "w", newline="") as dop_f:
        raw_writer = csv.DictWriter(raw_f, fieldnames=raw_fields)
        dop_writer = csv.DictWriter(dop_f, fieldnames=doppler_fields)
        raw_writer.writeheader()
        dop_writer.writeheader()

        for start, end in _epoch_groups(obs):
            counters["epochs_total"] += 1
            time = obs.data[start].time
            week, tow = _rtk_time_to_week_tow(time)
            if reference_tow_bounds is not None:
                ref_start, ref_end = reference_tow_bounds
                if tow < ref_start or tow > ref_end:
                    counters["epochs_outside_reference_skipped"] += 1
                    continue
            candidates = []
            epoch_rows = []

            for idx in range(start, end):
                obsd = obs.data[idx]
                sys_id, sys_name, prn = _sat_sys_prn(obsd.sat)
                counters[f"obs_sys_{sys_name}"] += 1
                if not _select_system(sys_id, systems):
                    continue
                raw_pr = float(obsd.P[0])
                prange_pc, code_bias_corr_m = _rtklib_prange_single_frequency(obsd, nav, sys_id)
                if not np.isfinite(raw_pr) or raw_pr <= 0.0 or prange_pc <= 0.0:
                    continue
                try:
                    sat_xyz, sat_vel, sat_clk_s, sat_clk_drift_sps, vare, svh = _rtklib_sat_state(
                        time, obsd, nav, opt.sateph
                    )
                except Exception:
                    counters["satposs_failed"] += 1
                    continue
                if not np.all(np.isfinite(sat_xyz)) or np.linalg.norm(sat_xyz) < 1.0:
                    counters["satpos_invalid"] += 1
                    continue
                sat_clk_m = rtklib.CLIGHT * sat_clk_s
                sat_clk_drift_mps = rtklib.CLIGHT * sat_clk_drift_sps
                signal_travel_time_s = raw_pr / rtklib.CLIGHT
                sat_xyz_sagnac = _rotate_satellite_for_earth_rotation(sat_xyz, signal_travel_time_s)
                code = int(obsd.code[0])
                freq = float(rtklib.sat2freq(int(obsd.sat), code, nav))
                lam = rtklib.CLIGHT / freq if freq > 0.0 else float("nan")
                candidates.append(
                    {
                        "sys": sys_name,
                        "sat_no": int(obsd.sat),
                        "sat_xyz": sat_xyz_sagnac,
                        "raw_pr": raw_pr,
                        "prange_pc": prange_pc,
                        "sat_clk_m": sat_clk_m,
                    }
                )
                epoch_rows.append(
                    {
                        "obsd": obsd,
                        "epoch_offset": idx - start,
                        "sys": sys_name,
                        "prn": prn,
                        "sat_no": int(obsd.sat),
                        "raw_pr": raw_pr,
                        "prange_pc": prange_pc,
                        "code_bias_corr_m": code_bias_corr_m,
                        "carrier_phase_cycle": float(obsd.L[0]),
                        "doppler_hz": float(obsd.D[0]),
                        "snr_dbhz": float(obsd.SNR[0]) * rtklib.SNR_UNIT,
                        "code": code,
                        "lambda_m": lam,
                        "sat_xyz": sat_xyz_sagnac,
                        "sat_xyz_unrotated": sat_xyz,
                        "sat_vel": sat_vel,
                        "sat_clk_m": sat_clk_m,
                        "sat_clk_drift_mps": sat_clk_drift_mps,
                        "vare": vare,
                        "svh": svh,
                        "nav": nav,
                    }
                )

            pnt = _rtklib_pntpos_epoch(obs, start, end, nav, opt)
            if pnt is None:
                counters["epochs_pntpos_no_valid_rr_skipped"] += 1
                continue
            rec_xyz = pnt["rr"].copy()
            if pnt["stat"]:
                counters["epochs_pntpos_stat_ok"] += 1
            else:
                counters["epochs_pntpos_stat_failed_but_rr_used"] += 1

            visible_rows = []
            for row in epoch_rows:
                if pnt is not None:
                    az, el = pnt["azel"][row["epoch_offset"]]
                    pos = _ecef_to_pos(rec_xyz)
                    azel = rtklib.Arr1Ddouble(2)
                    azel[0] = az
                    azel[1] = el
                else:
                    _, _, az, el, pos, azel = _line_of_sight_and_azel(rec_xyz, row["sat_xyz"])
                if (not np.isfinite(el)) or el < 0.0:
                    counters["below_horizon_rows_skipped"] += 1
                    continue
                iono_m, trop_m, iono_var, trop_var = _iono_tropo(
                    time, nav, row["sat_no"], pos, azel, opt.ionoopt, opt.tropopt
                )
                iono_m = _scale_iono_l1_to_obscode(iono_m, rtklib.SYS_CMP if row["sys"] == "C" else rtklib.SYS_GPS, row["sat_no"], row["code"], nav)
                visible = bool(el >= opt.elmin)
                pr_corr = row["prange_pc"] + row["sat_clk_m"] - iono_m - trop_m
                gogps_weight, gogps_q = _official_gogps_weight(row["snr_dbhz"], math.degrees(el))
                row["az_rad"] = az
                row["el_rad"] = el
                row["gogps_weight"] = gogps_weight
                if visible:
                    visible_rows.append(row)
                raw_writer.writerow(
                    {
                        "week": week,
                        "tow": f"{tow:.9f}",
                        "sys": row["sys"],
                        "prn": row["prn"],
                        "sat_no": row["sat_no"],
                        "total_sv": len(epoch_rows),
                        "pseudorange_corr_m": f"{pr_corr:.6f}",
                        "pseudorange_raw_m": f"{row['raw_pr']:.6f}",
                        "carrier_phase_cycle": f"{row['carrier_phase_cycle']:.6f}",
                        "lambda_m": f"{row['lambda_m']:.12f}",
                        "doppler_hz": f"{row['doppler_hz']:.6f}",
                        "snr_dbhz": f"{row['snr_dbhz']:.3f}",
                        "elevation_deg": f"{math.degrees(el):.6f}",
                        "azimuth_deg": f"{math.degrees(az):.6f}",
                        "iono_m": f"{iono_m:.6f}",
                        "trop_m": f"{trop_m:.6f}",
                        "iono_var": f"{iono_var:.6f}",
                        "trop_var": f"{trop_var:.6f}",
                        "sat_clk_m": f"{row['sat_clk_m']:.6f}",
                        "sat_clk_drift_mps": f"{row['sat_clk_drift_mps']:.9f}",
                        "sat_x_m": f"{row['sat_xyz'][0]:.6f}",
                        "sat_y_m": f"{row['sat_xyz'][1]:.6f}",
                        "sat_z_m": f"{row['sat_xyz'][2]:.6f}",
                        "sat_vx_mps": f"{row['sat_vel'][0]:.9f}",
                        "sat_vy_mps": f"{row['sat_vel'][1]:.9f}",
                        "sat_vz_mps": f"{row['sat_vel'][2]:.9f}",
                        "receiver_x_m": f"{rec_xyz[0]:.6f}",
                        "receiver_y_m": f"{rec_xyz[1]:.6f}",
                        "receiver_z_m": f"{rec_xyz[2]:.6f}",
                        "code_bias_corr_m": f"{row['code_bias_corr_m']:.6f}",
                        "gogps_weight": f"{gogps_weight:.12f}",
                        "gogps_q": f"{gogps_q:.12f}",
                        "visible": int(visible),
                    }
                )
                counters["raw_rows"] += 1
                if visible:
                    counters["visible_rows"] += 1

            dop = _doppler_velocity_ls(visible_rows, rec_xyz)
            if dop is not None:
                vel, clock_drift, res_norm, dop_used = dop
                doppler_std = max(float(args.doppler_default_std_mps), float(res_norm), 1.0e-3)
                cov_scale = max(float(args.ekf_doppler_cov_scale), 1.0e-12)
                doppler_cov_diag = (doppler_std * doppler_std) / cov_scale
                dop_writer.writerow(
                    {
                        "week": week,
                        "tow": f"{tow:.9f}",
                        "vx_ecef_mps": f"{vel[0]:.9f}",
                        "vy_ecef_mps": f"{vel[1]:.9f}",
                        "vz_ecef_mps": f"{vel[2]:.9f}",
                        "clock_drift_mps": f"{clock_drift:.9f}",
                        "cov_x": f"{doppler_cov_diag:.9f}",
                        "cov_y": f"{doppler_cov_diag:.9f}",
                        "cov_z": f"{doppler_cov_diag:.9f}",
                        "doppler_res_norm": f"{res_norm:.9f}",
                        "used_sats": dop_used,
                        "doppler_velocity_std_mps": f"{doppler_std:.9f}",
                    }
                )
                counters["doppler_rows"] += 1

    summary_path = out_dir / "pyrtklib_export_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"python={sys.executable}\n")
        f.write(f"pyrtklib={getattr(rtklib, 'VER_RTKLIB', 'unknown')}\n")
        f.write(f"obs_path={obs_path}\n")
        f.write(f"nav_paths={';'.join(str(p) for p in nav_paths)}\n")
        if reference_tow_bounds is not None:
            f.write(f"reference_tow_start={reference_tow_bounds[0]:.9f}\n")
            f.write(f"reference_tow_end={reference_tow_bounds[1]:.9f}\n")
        f.write(f"station={_arr_to_str(sta.name)}\n")
        f.write(f"obs_count={obs.n}\n")
        f.write(f"nav_eph_count={nav.n}\n")
        for key in sorted(counters):
            f.write(f"{key}={counters[key]}\n")
        f.write(f"raw_csv={raw_csv}\n")
        f.write(f"doppler_csv={doppler_csv}\n")

    print("[PYRTKLIB_EXPORT] completed")
    print(f"  raw_csv={raw_csv}")
    print(f"  doppler_csv={doppler_csv}")
    print(f"  summary={summary_path}")
    print(f"  raw_rows={counters['raw_rows']} visible_rows={counters['visible_rows']} doppler_rows={counters['doppler_rows']}")
    print(
        "  epochs_total="
        f"{counters['epochs_total']} "
        f"pntpos_stat_ok={counters['epochs_pntpos_stat_ok']} "
        f"pntpos_stat_failed_but_rr_used={counters['epochs_pntpos_stat_failed_but_rr_used']} "
        f"pntpos_no_valid_rr_skipped={counters['epochs_pntpos_no_valid_rr_skipped']}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Export pyrtklib-preprocessed GPS+BDS GNSS CSV files.")
    parser.add_argument("--obs", default=str(PROJECT_DIR / "data" / "rinex" / "RINEX" / "COM3_190428_124409.obs"))
    parser.add_argument(
        "--nav",
        nargs="+",
        default=[
            str(PROJECT_DIR / "data" / "rinex" / "RINEX" / "hksc1180.19n"),
            str(PROJECT_DIR / "data" / "rinex" / "RINEX" / "hksc1180.19b"),
        ],
    )
    parser.add_argument("--output-dir", default=str(PROJECT_DIR / "data" / "gnss_preprocessed"))
    parser.add_argument("--systems", nargs="+", default=["G", "C"], help="GNSS systems to export: G/GPS and C/BDS.")
    parser.add_argument("--min-sats", type=int, default=4)
    parser.add_argument("--min-elevation-deg", type=float, default=5.0)
    parser.add_argument(
        "--doppler-default-std-mps",
        type=float,
        default=0.5,
        help="Minimum Doppler velocity standard deviation, matching the C++ TC configuration default.",
    )
    parser.add_argument(
        "--ekf-doppler-cov-scale",
        type=float,
        default=25.0,
        help="Store Doppler covariance inverse-scaled so the EKF effective covariance matches the scalar sigma.",
    )
    parser.add_argument(
        "--reference-csv",
        default=str(
            PROJECT_DIR
            / "data"
            / "UrbanNav-HK-Data20190428"
            / "IMU-Reference UrbanNav-HK-Data20190428"
            / "reference.csv"
        ),
        help="Optional reference CSV used only to seed the per-epoch WLS receiver approximation.",
    )
    parser.add_argument(
        "--init-blh",
        type=float,
        nargs=3,
        default=[22.301155545, 114.179000313, 6.6],
        metavar=("LAT_DEG", "LON_DEG", "H_M"),
        help="Fallback initial receiver BLH if RINEX header/reference is unavailable.",
    )
    return parser.parse_args()


def main():
    export_preprocessed(parse_args())


if __name__ == "__main__":
    main()
