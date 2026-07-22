#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Finite-difference consistency check for the TC EKF error-state model.

This script does not run the filter. It checks whether the error-state
transition used in ``tc_ekf.error_state`` is consistent with the actual INS
mechanization and the current feedback convention.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC_DIR = os.path.join(PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common.earth import Earth  # noqa: E402
from common.rotation import RotationUtils as RU  # noqa: E402
from common.types import IMU  # noqa: E402
from fileio.imufileloader import ImuFileLoader  # noqa: E402
from ins.mechanization import INSMech  # noqa: E402
from ins.state import PVA  # noqa: E402
from tc_ekf.error_state import (  # noqa: E402
    ERR_STATE_SIZE,
    IDX_BA,
    IDX_BG,
    IDX_P,
    IDX_THETA,
    IDX_V,
    feedback_error_state,
)


def _resolve_project_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(PROJECT_DIR, path))


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _init_pva_from_config(cfg: dict) -> PVA:
    initial = cfg.get("initial_state", {})
    blh_deg = initial["position_blh_deg_m"]
    vel = initial["velocity_ned_mps"]
    rpy_deg = initial["attitude_rpy_deg"]

    pva = PVA()
    pva.pos = np.array([math.radians(blh_deg[0]), math.radians(blh_deg[1]), float(blh_deg[2])], dtype=float)
    pva.vel = np.asarray(vel, dtype=float).reshape(3)
    pva.att.euler = np.radians(np.asarray(rpy_deg, dtype=float).reshape(3))
    pva.att.cbn = RU.euler2matrix(pva.att.euler)
    pva.att.qbn = RU.euler2quaternion(pva.att.euler)
    return pva


def _copy_pva(pva: PVA) -> PVA:
    out = PVA()
    out.pos = np.asarray(pva.pos, dtype=float).copy()
    out.vel = np.asarray(pva.vel, dtype=float).copy()
    out.att.euler = np.asarray(pva.att.euler, dtype=float).copy()
    out.att.cbn = np.asarray(pva.att.cbn, dtype=float).copy()
    out.att.qbn = np.asarray(pva.att.qbn, dtype=float).copy()
    return out


def _copy_imu(imu: IMU) -> IMU:
    out = IMU()
    out.time = float(imu.time)
    out.dt = float(imu.dt)
    out.dtheta = np.asarray(imu.dtheta, dtype=float).copy()
    out.dvel = np.asarray(imu.dvel, dtype=float).copy()
    out.odovel = float(getattr(imu, "odovel", 0.0))
    return out


def _apply_imu_bias(imu: IMU, gyro_bias_radps: np.ndarray, acc_bias_mps2: np.ndarray) -> IMU:
    imu.dtheta = imu.dtheta - np.asarray(gyro_bias_radps, dtype=float).reshape(3) * imu.dt
    imu.dvel = imu.dvel - np.asarray(acc_bias_mps2, dtype=float).reshape(3) * imu.dt
    return imu


def _load_imu_pair_at(imu_path: str, rate_hz: int, start_tow: float):
    loader = ImuFileLoader(imu_path, columns=9, rate=rate_hz)
    prev = loader.next()
    cur = loader.next()
    while cur is not None and cur.time < start_tow:
        prev = cur
        cur = loader.next()
    if prev is None or cur is None:
        raise RuntimeError("Could not load an IMU pair at requested start time")
    return prev, cur


def _transition_phi_current(pva: PVA, imu_corr: IMU) -> np.ndarray:
    dt = float(imu_corr.dt)
    Phi = np.eye(ERR_STATE_SIZE)
    F = np.zeros((ERR_STATE_SIZE, ERR_STATE_SIZE), dtype=float)
    fb = np.asarray(imu_corr.dvel, dtype=float).reshape(3) / dt
    wb = np.asarray(imu_corr.dtheta, dtype=float).reshape(3) / dt
    Cbn = np.asarray(pva.att.cbn, dtype=float).reshape(3, 3)
    F[IDX_P, IDX_V] = np.eye(3)
    F[IDX_V, IDX_THETA] = RU.skewSymmetric(Cbn @ fb)
    F[IDX_V, IDX_BA] = -Cbn
    F[IDX_THETA, IDX_THETA] = -RU.skewSymmetric(wb)
    F[IDX_THETA, IDX_BG] = Cbn
    return Phi + F * dt


def _extract_error(nom: PVA, pert: PVA) -> np.ndarray:
    dx = np.zeros(ERR_STATE_SIZE, dtype=float)
    dx[IDX_P] = Earth.global2local(nom.pos, pert.pos)
    dx[IDX_V] = np.asarray(pert.vel, dtype=float) - np.asarray(nom.vel, dtype=float)
    rel = np.asarray(pert.att.cbn, dtype=float) @ np.asarray(nom.att.cbn, dtype=float).T
    # feedback convention is C_corrected = (I - [dtheta]x) C_nominal.
    dx[IDX_THETA] = -Rotation.from_matrix(rel).as_rotvec()
    return dx


def _propagate_once(pva: PVA, imupre: IMU, imucur: IMU, gyro_bias: np.ndarray, acc_bias: np.ndarray) -> PVA:
    imupre_corr = _apply_imu_bias(_copy_imu(imupre), gyro_bias, acc_bias)
    imucur_corr = _apply_imu_bias(_copy_imu(imucur), gyro_bias, acc_bias)
    return INSMech.insMech(_copy_pva(pva), imupre_corr, imucur_corr)


def _write_csv(path: str, rows: list[dict], fields: list[str]):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Check TC error-state propagation consistency with finite differences.")
    parser.add_argument("--config", default=os.path.join(PROJECT_DIR, "config", "tc_gins.yaml"))
    parser.add_argument("--out-dir", default=os.path.join(PROJECT_DIR, "outputs", "error_state_consistency"))
    parser.add_argument("--start-tow", type=float, default=None)
    parser.add_argument("--eps-pos", type=float, default=0.01)
    parser.add_argument("--eps-vel", type=float, default=0.01)
    parser.add_argument("--eps-att", type=float, default=1.0e-5)
    parser.add_argument("--eps-bg", type=float, default=1.0e-5)
    parser.add_argument("--eps-ba", type=float, default=1.0e-4)
    args = parser.parse_args()

    cfg = _load_config(args.config)
    imu_path = _resolve_project_path(cfg["data"]["imu_path"])
    rate_hz = int(cfg.get("process", {}).get("imu_rate_hz", 100))
    start_tow = float(cfg.get("process", {}).get("start_time", 0.0)) if args.start_tow is None else args.start_tow
    imupre, imucur = _load_imu_pair_at(imu_path, rate_hz, start_tow)
    pva0 = _init_pva_from_config(cfg)

    nom1 = _propagate_once(pva0, imupre, imucur, np.zeros(3), np.zeros(3))
    Phi = _transition_phi_current(pva0, imucur)

    tests = []
    for block_name, block, eps in [
        ("pos", IDX_P, args.eps_pos),
        ("vel", IDX_V, args.eps_vel),
        ("att", IDX_THETA, args.eps_att),
        ("bg", IDX_BG, args.eps_bg),
        ("ba", IDX_BA, args.eps_ba),
    ]:
        for axis in range(3):
            dx0 = np.zeros(ERR_STATE_SIZE, dtype=float)
            dx0[block.start + axis] = eps
            tests.append((f"{block_name}_{axis}", dx0))

    rows = []
    for name, dx0 in tests:
        pva_pert = _copy_pva(pva0)
        gyro_bias = np.zeros(3, dtype=float)
        acc_bias = np.zeros(3, dtype=float)
        pva_pert, _, _, gyro_bias, acc_bias, _, _ = feedback_error_state(pva_pert, dx0, 0.0, 0.0, gyro_bias, acc_bias)
        pert1 = _propagate_once(pva_pert, imupre, imucur, gyro_bias, acc_bias)
        fd = _extract_error(nom1, pert1)
        an = Phi @ dx0
        diff = fd - an
        rows.append(
            {
                "test": name,
                "fd_pos": np.linalg.norm(fd[IDX_P]),
                "an_pos": np.linalg.norm(an[IDX_P]),
                "diff_pos": np.linalg.norm(diff[IDX_P]),
                "fd_vel": np.linalg.norm(fd[IDX_V]),
                "an_vel": np.linalg.norm(an[IDX_V]),
                "diff_vel": np.linalg.norm(diff[IDX_V]),
                "fd_att": np.linalg.norm(fd[IDX_THETA]),
                "an_att": np.linalg.norm(an[IDX_THETA]),
                "diff_att": np.linalg.norm(diff[IDX_THETA]),
                "cos_vel": np.nan,
                "cos_att": np.nan,
                "fd_vector": " ".join(f"{v:.9e}" for v in fd[:15]),
                "an_vector": " ".join(f"{v:.9e}" for v in an[:15]),
                "diff_vector": " ".join(f"{v:.9e}" for v in diff[:15]),
            }
        )
        for key, sl in [("vel", IDX_V), ("att", IDX_THETA)]:
            a = fd[sl]
            b = an[sl]
            denom = np.linalg.norm(a) * np.linalg.norm(b)
            if denom > 0:
                rows[-1][f"cos_{key}"] = float(np.dot(a, b) / denom)

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, "error_state_consistency.csv")
    fields = list(rows[0].keys())
    _write_csv(csv_path, rows, fields)

    lines = [
        "[ERROR_STATE_CONSISTENCY]",
        f"imu_path={imu_path}",
        f"start_tow={start_tow:.6f}",
        f"imu_pair=({imupre.time:.9f},{imucur.time:.9f})",
        f"dt={imucur.dt:.9f}",
        f"csv={csv_path}",
        "",
        "[KEY_ROWS]",
    ]
    for row in rows:
        if row["test"].startswith(("att_", "bg_", "ba_")):
            lines.append(
                f"{row['test']}: "
                f"vel(fd/an/diff)=({row['fd_vel']:.3e},{row['an_vel']:.3e},{row['diff_vel']:.3e}) cos_vel={row['cos_vel']} "
                f"att(fd/an/diff)=({row['fd_att']:.3e},{row['an_att']:.3e},{row['diff_att']:.3e}) cos_att={row['cos_att']}"
            )
    txt_path = os.path.join(args.out_dir, "error_state_consistency_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
