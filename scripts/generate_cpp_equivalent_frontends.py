#!/usr/bin/python3
# -*- coding: utf-8 -*-

"""Generate Python-readable TC frontend CSVs from C++ TC-GINS frontend exports.

The EKF/MHE backend in this repository reads ``gnss_raw.csv`` and
``doppler_velocity.csv``.  The reference C++ TC-GINS pipeline writes a single
``tc_gnss_pseudorange.csv`` with the same physical quantities but different
column names.  This script keeps the Python reader unchanged and regenerates
dataset-local frontend products with C++-equivalent semantics.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from convert_cpp_tc_frontend import convert


PROJECT_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_DIR = PROJECT_DIR.parent


DATASETS = {
    "HK2019": {
        "cpp_csv": WORKSPACE_DIR
        / "KF-GINS"
        / "TC-GINS"
        / "datasets"
        / "urbannav"
        / "converted"
        / "20190428"
        / "tc_gnss_pseudorange.csv",
        "out_dir": PROJECT_DIR / "data" / "HK2019" / "cpp_frontend",
    },
    "HK2020": {
        "cpp_csv": WORKSPACE_DIR
        / "KF-GINS"
        / "TC-GINS"
        / "datasets"
        / "addition"
        / "HK2020"
        / "tc_gnss_pseudorange.csv",
        "out_dir": PROJECT_DIR / "data" / "HK2020" / "cpp_frontend",
    },
    "Tokyo_Odaiba": {
        "cpp_csv": WORKSPACE_DIR
        / "KF-GINS"
        / "TC-GINS"
        / "datasets"
        / "addition"
        / "Tokyo_Odaiba"
        / "tc_gnss_pseudorange.csv",
        "out_dir": PROJECT_DIR / "data" / "Tokyo" / "Odaiba" / "cpp_frontend",
    },
    "Tokyo_Shinjuku": {
        "cpp_csv": WORKSPACE_DIR
        / "KF-GINS"
        / "TC-GINS"
        / "datasets"
        / "addition"
        / "Tokyo_Shinjuku"
        / "tc_gnss_pseudorange.csv",
        "out_dir": PROJECT_DIR / "data" / "Tokyo" / "Shinjuku" / "cpp_frontend",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DATASETS.keys()),
        choices=list(DATASETS.keys()),
        help="Datasets to regenerate.",
    )
    parser.add_argument("--doppler-default-std-mps", type=float, default=0.5)
    parser.add_argument(
        "--ekf-doppler-cov-scale",
        type=float,
        default=25.0,
        help="Stored covariance is inverse-scaled so EKF effective R matches the C++ scalar Doppler sigma.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for name in args.datasets:
        spec = DATASETS[name]
        cpp_csv = Path(spec["cpp_csv"])
        out_dir = Path(spec["out_dir"])
        if not cpp_csv.exists():
            raise FileNotFoundError(f"{name}: missing C++ frontend CSV: {cpp_csv}")
        summary = convert(
            cpp_csv,
            out_dir,
            doppler_default_std_mps=args.doppler_default_std_mps,
            ekf_doppler_cov_scale=args.ekf_doppler_cov_scale,
        )
        print(f"[CPP_EQUIV_FRONTEND] {name}")
        for key, value in summary.items():
            print(f"  {key}={value}")


if __name__ == "__main__":
    main()
