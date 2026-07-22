#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Run TC EKF/MHE per dataset and write dataset-local comparison outputs."""

from __future__ import annotations

import argparse
import csv
import math
import re
import subprocess
import sys
import time
from bisect import bisect_left
from pathlib import Path

import numpy as np
import yaml


PROJECT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common.earth import Earth  # noqa: E402


DATASETS = [
    ("HK2019", PROJECT_DIR / "config" / "tc_gins.yaml"),
    ("HK2020", PROJECT_DIR / "config" / "tc_gins_rosbag_2020_03_14_16_45_35.yaml"),
    ("Tokyo_Odaiba", PROJECT_DIR / "config" / "tc_gins_tokyo_odaiba.yaml"),
    ("Tokyo_Shinjuku", PROJECT_DIR / "config" / "tc_gins_tokyo_shinjuku.yaml"),
]

BOOLEAN_OPTIONAL_KEYS = {
    "doppler_full_error_feedback",
    "pr_use_paper_weight",
    "pr_use_paper_covariance",
    "pr_use_cn0_elevation_weight",
    "pr_use_residual_adaptive_weight",
    "reset_prior_on_failure",
    "mhe_use_doppler_direct_velocity",
    "mhe_enable_solution_rejection",
    "use_analytic_jac",
    "use_jac_sparsity",
}


def _project_path(path_text: str | Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return PROJECT_DIR / path


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def _write_yaml(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def _make_method_config(base_cfg: dict, method: str) -> dict:
    cfg = dict(base_cfg)
    filt = dict(cfg.get("filter", {}) or {})
    if method == "EKF":
        filt["mode"] = "TC_EKF"
    elif method == "MHE":
        filt["mode"] = "TC_MHE"
    else:
        raise ValueError(f"unsupported method: {method}")
    cfg["filter"] = filt
    return cfg


def _configured_datasets(exp_cfg: dict) -> list[tuple[str, Path]]:
    entries = exp_cfg.get("datasets", None)
    if not entries:
        return DATASETS

    datasets = []
    for entry in entries:
        if entry is None:
            continue
        if isinstance(entry, str):
            name = entry
            cfg_path = PROJECT_DIR / "config" / entry
            if cfg_path.suffix.lower() not in (".yaml", ".yml"):
                cfg_path = PROJECT_DIR / "config" / f"{entry}.yaml"
        else:
            if not bool(entry.get("enabled", True)):
                continue
            name = str(entry.get("name", "")).strip()
            cfg_text = entry.get("config", "")
            if not name or not cfg_text:
                raise ValueError(f"invalid dataset entry: {entry}")
            cfg_path = _project_path(cfg_text)
        datasets.append((name, cfg_path))
    return datasets


def _configured_methods(exp_cfg: dict) -> list[str]:
    tc_cfg = exp_cfg.get("tc", {}) or {}
    methods = tc_cfg.get("methods", exp_cfg.get("methods", ["EKF", "MHE"]))
    out = []
    for method in methods:
        m = str(method).strip().upper()
        if m in ("KF", "TC_KF", "TC_EKF"):
            m = "EKF"
        if m in ("TC_MHE", "MHE_CLOSED_LOOP"):
            m = "MHE"
        if m not in ("EKF", "MHE"):
            raise ValueError(f"unsupported method in YAML: {method}")
        if m not in out:
            out.append(m)
    return out


def _append_cli_options(cmd: list[str], options: dict | None) -> None:
    if not options:
        return
    for key, value in options.items():
        if value is None:
            continue
        flag = "--" + str(key).replace("_", "-")
        if isinstance(value, bool):
            if value:
                cmd.append(flag)
            elif key in BOOLEAN_OPTIONAL_KEYS:
                cmd.append("--no-" + str(key).replace("_", "-"))
        elif isinstance(value, (list, tuple)):
            cmd.append(flag)
            cmd.extend(str(v) for v in value)
        else:
            cmd.extend([flag, str(value)])


def _dataset_method_overrides(exp_cfg: dict, dataset: str, method: str) -> dict:
    dataset_args = exp_cfg.get("dataset_args", {}) or {}
    override = dataset_args.get(dataset, {}) or {}
    out: dict = {}
    out.update(dict(override.get("common_args", {}) or {}))

    method_key = "tc_ekf" if method == "EKF" else "tc_mhe"
    method_override = override.get(method_key, {}) or {}
    if "args" in method_override:
        out.update(dict(method_override.get("args", {}) or {}))
    else:
        # Allow the concise form:
        # dataset_args:
        #   DatasetName:
        #     tc_ekf:
        #       doppler_cov_scale: 2500.0
        out.update(dict(method_override))
    return out


def _method_options(exp_cfg: dict, method: str, dataset: str | None = None) -> dict:
    common = dict((exp_cfg.get("common_args", {}) or {}))
    if method == "EKF":
        specific = dict((exp_cfg.get("tc_ekf", {}) or {}).get("args", {}) or {})
    else:
        specific = dict((exp_cfg.get("tc_mhe", {}) or {}).get("args", {}) or {})
    common.update(specific)
    if dataset is not None:
        common.update(_dataset_method_overrides(exp_cfg, dataset, method))
    return common


def _max_ref_dt(exp_cfg: dict) -> float:
    for section in ("common_args", "tc_ekf", "tc_mhe"):
        obj = exp_cfg.get(section, {}) or {}
        if section in ("tc_ekf", "tc_mhe"):
            obj = obj.get("args", {}) or {}
        if obj.get("max_ref_dt", None) is not None:
            return float(obj["max_ref_dt"])
    return 0.51


def _run(cmd: list[str], cwd: Path, log_path: Path) -> tuple[int, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tic = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="ignore") as log:
        log.write("[COMMAND] " + " ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT)
        elapsed = float(time.perf_counter() - tic)
        log.write(f"\n[RUNTIME] exit_code={int(proc.returncode)} wall_time_s={elapsed:.6f}\n")
    return int(proc.returncode), elapsed


def _load_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [{str(k).strip(): v for k, v in row.items()} for row in csv.DictReader(f)]


def _float(row: dict, key: str, default=np.nan) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _load_reference(path: Path) -> tuple[list[dict], list[float]]:
    rows = []
    for row in _load_csv_rows(path):
        try:
            rows.append(
                {
                    "tow": float(row["GPS TOW (s)"]),
                    "blh": np.array(
                        [
                            math.radians(float(row["Latitude (deg)"])),
                            math.radians(float(row["Longitude (deg)"])),
                            float(row["Altitude (m)"]),
                        ],
                        dtype=float,
                    ),
                    "vel_ned": np.array(
                        [
                            float(row["North Velocity (m/s)"]),
                            float(row["East Velocity (m/s)"]),
                            -float(row["Up Velocity (m/s)"]),
                        ],
                        dtype=float,
                    ),
                    "rpy_deg": np.array(
                        [
                            float(row["Roll (deg)"]),
                            float(row["Pitch (deg)"]),
                            float(row["Heading (deg)"]),
                        ],
                        dtype=float,
                    ),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    rows.sort(key=lambda item: item["tow"])
    return rows, [row["tow"] for row in rows]


def _nearest_reference(ref_rows: list[dict], ref_tows: list[float], tow: float, max_dt: float):
    idx = bisect_left(ref_tows, tow)
    candidates = []
    if idx < len(ref_rows):
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)
    if not candidates:
        return None
    best = min(candidates, key=lambda i: abs(ref_rows[i]["tow"] - tow))
    if abs(ref_rows[best]["tow"] - tow) > max_dt:
        return None
    return ref_rows[best]


def _wrap_angle_deg(angle: np.ndarray) -> np.ndarray:
    return (angle + 180.0) % 360.0 - 180.0


def _finite(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def _rms(values: np.ndarray) -> float:
    values = _finite(values)
    if values.size == 0:
        return math.nan
    return float(np.sqrt(np.mean(values * values)))


def _mean_abs(values: np.ndarray) -> float:
    values = _finite(values)
    if values.size == 0:
        return math.nan
    return float(np.mean(np.abs(values)))


def _mean(values: np.ndarray) -> float:
    values = _finite(values)
    if values.size == 0:
        return math.nan
    return float(np.mean(values))


def _estimator_errors(
    rows: list[dict],
    method: str,
    ref_rows: list[dict],
    ref_tows: list[float],
    max_ref_dt: float,
) -> dict[str, np.ndarray]:
    out = {
        "pos_n": [],
        "pos_e": [],
        "pos_d": [],
        "pos_h": [],
        "pos_3d": [],
        "vel_n": [],
        "vel_e": [],
        "vel_d": [],
        "vel_h": [],
        "vel_3d": [],
        "att_r": [],
        "att_p": [],
        "att_y": [],
        "att_3d": [],
    }
    for row in rows:
        tow = _float(row, "tow")
        ref = _nearest_reference(ref_rows, ref_tows, tow, max_ref_dt)
        if ref is None:
            continue

        if method == "EKF":
            pos = np.array(
                [
                    math.radians(_float(row, "kf_lat_deg")),
                    math.radians(_float(row, "kf_lon_deg")),
                    _float(row, "kf_height_m"),
                ],
                dtype=float,
            )
            vel = np.array(
                [_float(row, "kf_vel_n_mps"), _float(row, "kf_vel_e_mps"), _float(row, "kf_vel_d_mps")],
                dtype=float,
            )
            rpy = np.array(
                [_float(row, "kf_roll_deg"), _float(row, "kf_pitch_deg"), _float(row, "kf_yaw_deg")],
                dtype=float,
            )
        else:
            pos = np.array(
                [
                    math.radians(_float(row, "lat_deg")),
                    math.radians(_float(row, "lon_deg")),
                    _float(row, "height_m"),
                ],
                dtype=float,
            )
            vel = np.array([_float(row, "vel_n_mps"), _float(row, "vel_e_mps"), _float(row, "vel_d_mps")], dtype=float)
            rpy = np.array([_float(row, "roll_deg"), _float(row, "pitch_deg"), _float(row, "yaw_deg")], dtype=float)

        if not np.all(np.isfinite(pos)) or not np.all(np.isfinite(vel)):
            continue

        pos_err = Earth.global2local(ref["blh"], pos)
        vel_err = vel - ref["vel_ned"]
        if np.all(np.isfinite(rpy)):
            att_err = _wrap_angle_deg(rpy - ref["rpy_deg"])
        else:
            att_err = np.full(3, np.nan, dtype=float)

        out["pos_n"].append(pos_err[0])
        out["pos_e"].append(pos_err[1])
        out["pos_d"].append(pos_err[2])
        out["pos_h"].append(float(np.linalg.norm(pos_err[:2])))
        out["pos_3d"].append(float(np.linalg.norm(pos_err)))
        out["vel_n"].append(vel_err[0])
        out["vel_e"].append(vel_err[1])
        out["vel_d"].append(vel_err[2])
        out["vel_h"].append(float(np.linalg.norm(vel_err[:2])))
        out["vel_3d"].append(float(np.linalg.norm(vel_err)))
        out["att_r"].append(att_err[0])
        out["att_p"].append(att_err[1])
        out["att_y"].append(att_err[2])
        out["att_3d"].append(float(np.linalg.norm(att_err)) if np.all(np.isfinite(att_err)) else math.nan)

    return {key: np.asarray(values, dtype=float) for key, values in out.items()}


def _metrics_from_errors(errors: dict[str, np.ndarray]) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {"samples": int(_finite(errors["pos_3d"]).size)}
    for axis in ("n", "e", "d"):
        metrics[f"pos_{axis}_rmse_m"] = _rms(errors[f"pos_{axis}"])
        metrics[f"pos_{axis}_mean_abs_m"] = _mean_abs(errors[f"pos_{axis}"])
        metrics[f"vel_{axis}_rmse_mps"] = _rms(errors[f"vel_{axis}"])
        metrics[f"vel_{axis}_mean_abs_mps"] = _mean_abs(errors[f"vel_{axis}"])
    for axis in ("r", "p", "y"):
        metrics[f"att_{axis}_rmse_deg"] = _rms(errors[f"att_{axis}"])
        metrics[f"att_{axis}_mean_abs_deg"] = _mean_abs(errors[f"att_{axis}"])

    metrics["pos_h_rmse_m"] = _rms(errors["pos_h"])
    metrics["pos_h_mean_m"] = _mean(errors["pos_h"])
    metrics["pos_3d_rmse_m"] = _rms(errors["pos_3d"])
    metrics["pos_3d_mean_m"] = _mean(errors["pos_3d"])
    metrics["vel_h_rmse_mps"] = _rms(errors["vel_h"])
    metrics["vel_h_mean_mps"] = _mean(errors["vel_h"])
    metrics["vel_3d_rmse_mps"] = _rms(errors["vel_3d"])
    metrics["vel_3d_mean_mps"] = _mean(errors["vel_3d"])
    metrics["att_3d_rmse_deg"] = _rms(errors["att_3d"])
    metrics["att_3d_mean_deg"] = _mean(errors["att_3d"])
    return metrics


def _method_nav_path(case_dir: Path, method: str) -> Path:
    if method == "EKF":
        return case_dir / "EKF" / "nav_tc_kf_stage3.csv"
    if method == "MHE":
        return case_dir / "MHE" / "tc_mhe_closed_loop_nav.csv"
    raise ValueError(method)


def _method_summary_path(case_dir: Path, method: str) -> Path:
    if method == "EKF":
        return case_dir / "EKF" / "tc_kf_stage3_summary.txt"
    if method == "MHE":
        return case_dir / "MHE" / "tc_mhe_closed_loop_summary.txt"
    raise ValueError(method)


def _method_log_path(case_dir: Path, dataset: str, method: str) -> Path:
    return case_dir / "logs" / f"{dataset}_{method}.log"


def _resolve_existing_output(
    case_dir: Path,
    dataset: str,
    method: str,
    fallback_outdir: Path | None,
) -> tuple[Path, Path, Path]:
    nav_path = _method_nav_path(case_dir, method)
    summary_path = _method_summary_path(case_dir, method)
    log_path = _method_log_path(case_dir, dataset, method)
    if nav_path.exists():
        return nav_path, summary_path, log_path

    if fallback_outdir is not None:
        fallback_case_dir = fallback_outdir / dataset
        fallback_nav = _method_nav_path(fallback_case_dir, method)
        if fallback_nav.exists():
            return (
                fallback_nav,
                _method_summary_path(fallback_case_dir, method),
                _method_log_path(fallback_case_dir, dataset, method),
            )

    return nav_path, summary_path, log_path


def _parse_summary(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" not in line or line.startswith("["):
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _read_previous_runtime_rows(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Read either the old method-row format or the new transposed format."""
    if not path.exists():
        return {}
    try:
        rows = _load_csv_rows(path)
    except Exception:
        return {}
    if not rows:
        return {}

    out: dict[tuple[str, str], dict[str, str]] = {}
    first = rows[0]
    if "method" in first:
        for row in rows:
            dataset = str(row.get("dataset", "")).strip()
            method = str(row.get("method", "")).strip().upper()
            if dataset and method:
                out[(dataset, method)] = {str(k): str(v) for k, v in row.items()}
        return out

    if "metric" in first and ("EKF" in first or "MHE" in first):
        for row in rows:
            dataset = str(row.get("dataset", "")).strip()
            metric = str(row.get("metric", "")).strip()
            if not dataset or not metric:
                continue
            for method in ("EKF", "MHE"):
                key = (dataset, method)
                out.setdefault(key, {"dataset": dataset, "method": method})
                out[key][metric] = str(row.get(method, "")).strip()
    return out


def _recover_wall_time_s(
    dataset: str,
    method: str,
    log_path: Path,
    previous_runtime_rows: dict[tuple[str, str], dict[str, str]],
) -> str:
    previous = previous_runtime_rows.get((dataset, method), {})
    previous_value = str(previous.get("wall_time_s", "")).strip()
    if previous_value:
        return previous_value

    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        matches = re.findall(r"wall_time_s=([0-9.eE+-]+)", text)
        if matches:
            return matches[-1]
    return ""


def _extract_metrics(
    dataset: str,
    method: str,
    nav_path: Path,
    summary_path: Path,
    log_path: Path,
    cfg_path: Path,
    max_ref_dt: float,
) -> dict:
    rows = _load_csv_rows(nav_path)
    cfg = _load_yaml(cfg_path)
    truth_path = _project_path(cfg["data"]["truth_path"])
    ref_rows, ref_tows = _load_reference(truth_path)
    errors = _estimator_errors(rows, method, ref_rows, ref_tows, max_ref_dt)
    metrics = _metrics_from_errors(errors)
    return {
        "dataset": dataset,
        "method": method,
        **metrics,
        "nav_path": str(nav_path),
        "summary_path": str(summary_path),
        "log_path": str(log_path),
    }


def _metric_specs() -> list[tuple[str, str, str]]:
    specs = [("samples", "matched reference samples", "count")]
    for prefix, name, unit in (
        ("pos", "position", "m"),
        ("vel", "velocity", "m/s"),
    ):
        suffix = "m" if prefix == "pos" else "mps"
        specs.extend(
            [
                (f"{prefix}_n_rmse_{suffix}", f"{name} north RMSE", unit),
                (f"{prefix}_e_rmse_{suffix}", f"{name} east RMSE", unit),
                (f"{prefix}_d_rmse_{suffix}", f"{name} down RMSE", unit),
                (f"{prefix}_n_mean_abs_{suffix}", f"{name} north mean abs error", unit),
                (f"{prefix}_e_mean_abs_{suffix}", f"{name} east mean abs error", unit),
                (f"{prefix}_d_mean_abs_{suffix}", f"{name} down mean abs error", unit),
                (f"{prefix}_h_rmse_{suffix}", f"{name} horizontal RMSE", unit),
                (f"{prefix}_h_mean_{suffix}", f"{name} horizontal mean error", unit),
                (f"{prefix}_3d_rmse_{suffix}", f"{name} 3D RMSE", unit),
                (f"{prefix}_3d_mean_{suffix}", f"{name} 3D mean error", unit),
            ]
        )
    specs.extend(
        [
            ("att_r_rmse_deg", "attitude roll RMSE", "deg"),
            ("att_p_rmse_deg", "attitude pitch RMSE", "deg"),
            ("att_y_rmse_deg", "attitude yaw RMSE", "deg"),
            ("att_r_mean_abs_deg", "attitude roll mean abs error", "deg"),
            ("att_p_mean_abs_deg", "attitude pitch mean abs error", "deg"),
            ("att_y_mean_abs_deg", "attitude yaw mean abs error", "deg"),
            ("att_3d_rmse_deg", "attitude 3D RMSE", "deg"),
            ("att_3d_mean_deg", "attitude 3D mean error", "deg"),
        ]
    )
    return specs


def _format_metric_value(value) -> str:
    if value == "":
        return ""
    try:
        v = float(value)
    except Exception:
        return str(value)
    if not np.isfinite(v):
        return ""
    if abs(v - round(v)) < 1.0e-12 and abs(v) < 1.0e9:
        return str(int(round(v)))
    return f"{v:.9e}"


def _write_result_compare_csv(path: Path, dataset: str, method_metrics: dict[str, dict]) -> None:
    rows = []
    for metric, label, unit in _metric_specs():
        ekf = method_metrics.get("EKF", {}).get(metric, "")
        mhe = method_metrics.get("MHE", {}).get(metric, "")
        try:
            diff = float(mhe) - float(ekf)
        except Exception:
            diff = ""
        rows.append(
            {
                "dataset": dataset,
                "metric": metric,
                "label": label,
                "unit": unit,
                "EKF": _format_metric_value(ekf),
                "MHE": _format_metric_value(mhe),
                "MHE_minus_EKF": _format_metric_value(diff),
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["dataset", "metric", "label", "unit", "EKF", "MHE", "MHE_minus_EKF"])
        writer.writeheader()
        writer.writerows(rows)


def _runtime_metric_specs() -> list[tuple[str, str, str]]:
    return [
        ("status", "run status", ""),
        ("wall_time_s", "total wall time", "s"),
        ("solved_windows", "solved MHE windows", "count"),
        ("failed_windows", "failed MHE windows", "count"),
        ("timing_propagation_s", "MHE propagation timing", "s"),
        ("timing_solve_total_s", "MHE solve total timing", "s"),
        ("timing_least_squares_s", "MHE least-squares timing", "s"),
    ]


def _write_runtime_compare_csv(path: Path, rows: list[dict]) -> None:
    grouped: dict[str, dict[str, dict]] = {}
    for row in rows:
        dataset = str(row.get("dataset", "")).strip()
        method = str(row.get("method", "")).strip().upper()
        if not dataset or not method:
            continue
        grouped.setdefault(dataset, {})[method] = row

    out_rows = []
    for dataset, methods in grouped.items():
        for metric, label, unit in _runtime_metric_specs():
            ekf = methods.get("EKF", {}).get(metric, "")
            mhe = methods.get("MHE", {}).get(metric, "")
            diff = ""
            if metric != "status":
                try:
                    if str(ekf).strip() and str(mhe).strip():
                        diff = float(mhe) - float(ekf)
                except Exception:
                    diff = ""
            out_rows.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "label": label,
                    "unit": unit,
                    "EKF": _format_metric_value(ekf),
                    "MHE": _format_metric_value(mhe),
                    "MHE_minus_EKF": _format_metric_value(diff),
                }
            )

    fieldnames = ["dataset", "metric", "label", "unit", "EKF", "MHE", "MHE_minus_EKF"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)


def _write_all_result_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = ["dataset", "metric", "label", "unit", "EKF", "MHE", "MHE_minus_EKF"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _read_result_compare_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return _load_csv_rows(path)


def _csv_has_data_rows(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            return next(reader, None) is not None
    except OSError:
        return False


def _plot_compare(
    dataset: str,
    cfg_path: Path,
    case_dir: Path,
    max_ref_dt: float,
    continue_on_failure: bool,
    dry_run: bool,
) -> tuple[str, float | str]:
    ekf_nav = _method_nav_path(case_dir, "EKF")
    mhe_nav = _method_nav_path(case_dir, "MHE")
    if not ekf_nav.exists() or not mhe_nav.exists():
        return "skipped_missing_nav", ""
    if not _csv_has_data_rows(ekf_nav) or not _csv_has_data_rows(mhe_nav):
        return "skipped_empty_nav", ""

    plot_dir = case_dir / "plot"
    plot_log = case_dir / "logs" / f"{dataset}_plot.log"
    cmd = [
        sys.executable,
        str(PROJECT_DIR / "scripts" / "plot_tc_kf_mhe_compare.py"),
        "--config",
        str(cfg_path),
        "--kf-nav",
        str(ekf_nav),
        "--mhe-nav",
        str(mhe_nav),
        "--out-dir",
        str(plot_dir),
        "--max-ref-dt",
        str(max_ref_dt),
    ]
    if dry_run:
        print(f"[TC_BATCH][DRY_RUN] dataset={dataset} plot")
        print("[TC_BATCH][DRY_RUN] command=" + " ".join(cmd))
        return "dry_run", ""

    code, elapsed = _run(cmd, PROJECT_DIR, plot_log)
    if code != 0:
        msg = f"{dataset} plot failed, see {plot_log}"
        if not continue_on_failure:
            raise RuntimeError(msg)
        print(f"[TC_BATCH][WARN] {msg}")
        return "failed", elapsed
    return "success", elapsed


def _build_method_command(method: str, tmp_cfg_path: Path, method_out: Path) -> list[str]:
    if method == "EKF":
        runner = PROJECT_DIR / "scripts" / "run_tc_kf_stage3.py"
    elif method == "MHE":
        runner = PROJECT_DIR / "scripts" / "run_tc_mhe_closed_loop.py"
    else:
        raise ValueError(method)
    return [sys.executable, str(runner), "--config", str(tmp_cfg_path), "--out-dir", str(method_out)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TC EKF/MHE per dataset and summarize comparison metrics.")
    parser.add_argument("--config", default=str(PROJECT_DIR / "config" / "tc_compare.yaml"))
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--skip-run", action="store_true", help="Only summarize existing outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands from the YAML without running them.")
    parser.add_argument("--no-plot", action="store_true", help="Do not generate per-dataset comparison figures.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Optional MHE max epochs for quick checks.")
    parser.add_argument("--profile-mhe-timing", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=None, help="Dataset names to run/summarize.")
    parser.add_argument("--methods", nargs="*", default=None, choices=["EKF", "MHE"], help="Methods to run/summarize.")
    parser.add_argument("--continue-on-failure", action="store_true", help="Keep summarizing other outputs after a run fails.")
    parser.add_argument(
        "--fallback-outdir",
        default=None,
        help="Optional existing output root used only for summarizing missing method outputs.",
    )
    parser.add_argument("--mhe-window-size", type=int, default=None, help="Override MHE window size for this batch run.")
    parser.add_argument("--mhe-max-nfev", type=int, default=None, help="Override MHE max_nfev for this batch run.")
    parser.add_argument(
        "--mhe-dynamics-weight-mode",
        choices=("fixed", "q_acc_ins"),
        default=None,
        help="Override the MHE dynamics whitening mode for an ablation run.",
    )
    parser.add_argument("--mhe-q-acc-ins-cov-inflation", type=float, default=None)
    parser.add_argument("--mhe-q-acc-ins-relative-eigen-floor", type=float, default=None)
    args = parser.parse_args()

    exp_cfg_path = _project_path(args.config)
    exp_cfg = _load_yaml(exp_cfg_path) if exp_cfg_path.exists() else {}
    run_cfg = exp_cfg.get("run", {}) or {}
    outdir = _project_path(args.outdir or run_cfg.get("output_dir", "./outputs/tc_ekf_mhe_compare"))
    fallback_outdir = _project_path(args.fallback_outdir) if args.fallback_outdir else None
    requested_datasets = set(args.datasets or [])
    requested_methods = set(args.methods or _configured_methods(exp_cfg))
    datasets = _configured_datasets(exp_cfg)
    skip_run = bool(args.skip_run or run_cfg.get("skip_run", False))
    continue_on_failure = bool(args.continue_on_failure or run_cfg.get("continue_on_failure", False))
    yaml_max_epochs = run_cfg.get("max_epochs", None)
    yaml_profile_mhe_timing = bool(run_cfg.get("profile_mhe_timing", False))
    max_ref_dt = _max_ref_dt(exp_cfg)

    all_result_rows = []
    all_runtime_rows = []
    failures = []

    for dataset, cfg_path in datasets:
        if requested_datasets and dataset not in requested_datasets:
            continue

        base_cfg = _load_yaml(cfg_path)
        case_dir = outdir / dataset
        config_dir = case_dir / "configs"
        log_dir = case_dir / "logs"
        method_metrics: dict[str, dict] = {}
        runtime_rows = []
        previous_runtime_rows = _read_previous_runtime_rows(case_dir / "runtime_compare.csv")

        for method in ("EKF", "MHE"):
            if method not in requested_methods:
                continue

            method_cfg = _make_method_config(base_cfg, method)
            tmp_cfg_path = config_dir / f"{dataset}_{method}.yaml"
            _write_yaml(tmp_cfg_path, method_cfg)

            method_out = case_dir / method
            log_path = log_dir / f"{dataset}_{method}.log"
            cmd = _build_method_command(method, tmp_cfg_path, method_out)
            _append_cli_options(cmd, _method_options(exp_cfg, method, dataset=dataset))
            if method == "MHE":
                max_epochs = args.max_epochs if args.max_epochs is not None else yaml_max_epochs
                if max_epochs is not None:
                    cmd.extend(["--max-epochs", str(max_epochs)])
                if args.mhe_window_size is not None:
                    cmd.extend(["--window-size", str(args.mhe_window_size)])
                if args.mhe_max_nfev is not None:
                    cmd.extend(["--max-nfev", str(args.mhe_max_nfev)])
                if args.mhe_dynamics_weight_mode is not None:
                    cmd.extend(["--mhe-dynamics-weight-mode", str(args.mhe_dynamics_weight_mode)])
                if args.mhe_q_acc_ins_cov_inflation is not None:
                    cmd.extend(["--mhe-q-acc-ins-cov-inflation", str(args.mhe_q_acc_ins_cov_inflation)])
                if args.mhe_q_acc_ins_relative_eigen_floor is not None:
                    cmd.extend(
                        [
                            "--mhe-q-acc-ins-relative-eigen-floor",
                            str(args.mhe_q_acc_ins_relative_eigen_floor),
                        ]
                    )
                if args.profile_mhe_timing or yaml_profile_mhe_timing:
                    cmd.append("--profile-timing")

            if args.dry_run:
                print(f"[TC_BATCH][DRY_RUN] dataset={dataset} method={method}")
                print("[TC_BATCH][DRY_RUN] command=" + " ".join(cmd))
                continue

            status = "existing" if skip_run else "success"
            wall_time = ""
            if not skip_run:
                print(f"[TC_BATCH] running dataset={dataset} method={method}")
                code, elapsed = _run(cmd, PROJECT_DIR, log_path)
                wall_time = f"{elapsed:.6f}"
                if code != 0:
                    status = "failed"
                    msg = f"{dataset} {method} failed, see {log_path}"
                    failures.append(msg)
                    runtime_rows.append(
                        {
                            "dataset": dataset,
                            "method": method,
                            "status": status,
                            "wall_time_s": wall_time,
                        }
                    )
                    _write_runtime_compare_csv(case_dir / "runtime_compare.csv", runtime_rows)
                    if not continue_on_failure:
                        raise RuntimeError(msg)
                    print(f"[TC_BATCH][WARN] {msg}")
                    continue

            nav_path, summary_path, resolved_log_path = _resolve_existing_output(
                case_dir,
                dataset,
                method,
                fallback_outdir,
            )
            if not wall_time:
                wall_time = _recover_wall_time_s(dataset, method, resolved_log_path, previous_runtime_rows)
            if not nav_path.exists():
                status = "missing_nav"
                msg = f"Missing nav output for {dataset} {method}: {nav_path}"
                failures.append(msg)
                runtime_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "status": status,
                        "wall_time_s": wall_time,
                    }
                )
                _write_runtime_compare_csv(case_dir / "runtime_compare.csv", runtime_rows)
                if not continue_on_failure:
                    raise FileNotFoundError(msg)
                print(f"[TC_BATCH][WARN] {msg}")
                continue

            summary = _parse_summary(summary_path)
            runtime_row = {
                "dataset": dataset,
                "method": method,
                "status": status,
                "wall_time_s": wall_time,
                "solved_windows": summary.get("solved_windows", ""),
                "failed_windows": summary.get("failed_windows", ""),
                "timing_propagation_s": summary.get("timing_propagation_s", ""),
                "timing_solve_total_s": summary.get("timing_solve_total_s", ""),
                "timing_least_squares_s": summary.get("timing_least_squares_s", ""),
            }
            runtime_rows.append(runtime_row)
            all_runtime_rows.append(runtime_row)

            method_metrics[method] = _extract_metrics(
                dataset,
                method,
                nav_path,
                summary_path,
                resolved_log_path,
                cfg_path,
                max_ref_dt,
            )

        if args.dry_run:
            if not args.no_plot:
                _plot_compare(dataset, cfg_path, case_dir, max_ref_dt, continue_on_failure, dry_run=True)
            continue

        if method_metrics:
            result_path = case_dir / "result_compare.csv"
            runtime_path = case_dir / "runtime_compare.csv"
            _write_result_compare_csv(result_path, dataset, method_metrics)
            _write_runtime_compare_csv(runtime_path, runtime_rows)
            all_result_rows.extend(_read_result_compare_rows(result_path))
            print(f"[TC_BATCH] wrote result comparison: {result_path}")
            print(f"[TC_BATCH] wrote runtime comparison: {runtime_path}")

        if not args.no_plot and {"EKF", "MHE"}.issubset(method_metrics):
            plot_status, plot_elapsed = _plot_compare(dataset, cfg_path, case_dir, max_ref_dt, continue_on_failure, False)
            print(f"[TC_BATCH] plot dataset={dataset} status={plot_status} elapsed_s={plot_elapsed}")

    if args.dry_run:
        return

    if not all_result_rows:
        raise RuntimeError("No successful outputs were available to summarize.")

    _write_all_result_csv(outdir / "result_compare_all.csv", all_result_rows)
    _write_runtime_compare_csv(outdir / "runtime_compare_all.csv", all_runtime_rows)
    print(f"[TC_BATCH] wrote all-dataset result comparison: {outdir / 'result_compare_all.csv'}")
    print(f"[TC_BATCH] wrote all-dataset runtime comparison: {outdir / 'runtime_compare_all.csv'}")

    if failures:
        failure_path = outdir / "tc_ekf_mhe_failures.txt"
        failure_path.write_text("\n".join(failures) + "\n", encoding="utf-8")
        print(f"[TC_BATCH] wrote failures: {failure_path}")


if __name__ == "__main__":
    main()
