#!/usr/bin/python3
# -*- coding: utf-8 -*-

import argparse
import csv
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _load_csv_table(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for row in reader:
            if not row:
                continue
            rows.append([float(item.strip()) for item in row])
    return header, np.asarray(rows, dtype=float)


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
            while len(types) < count:
                # This dataset keeps all types on one line, but keep parser safe.
                break
            obs_types[sys] = types[:count]
        if label == "END OF HEADER":
            break
    return obs_types, approx_xyz


def _parse_rinex_obs(path):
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
        epoch = {
            "calendar": (year, month, day, hour, minute, second),
            "seconds_of_day": hour * 3600.0 + minute * 60.0 + second,
            "flag": flag,
            "nsat_header": nsat,
            "satellites": [],
        }
        idx += 1
        for _ in range(nsat):
            if idx >= len(lines):
                break
            sat_line = lines[idx].rstrip("\n")
            sat = sat_line[:3].replace(" ", "")
            sys = sat[0] if sat else ""
            values = []
            types = obs_types.get(sys, [])
            payload = sat_line[3:]
            for obs_idx in range(len(types)):
                field = payload[obs_idx * 16:(obs_idx + 1) * 16]
                val_text = field[:14].strip()
                try:
                    value = float(val_text) if val_text else np.nan
                except ValueError:
                    value = np.nan
                values.append(value)
            obs = {name: values[i] for i, name in enumerate(types)}
            epoch["satellites"].append({"sat": sat, "sys": sys, "obs": obs})
            idx += 1
        epochs.append(epoch)
    return obs_types, approx_xyz, epochs


def _summarize_epochs(epochs):
    rows = []
    for epoch in epochs:
        sys_counter = Counter()
        pseudo_count = 0
        snr_values = []
        for item in epoch["satellites"]:
            sys = item["sys"]
            sys_counter[sys] += 1
            obs = item["obs"]
            for key, value in obs.items():
                if key.startswith("C") and np.isfinite(value):
                    pseudo_count += 1
                    break
            for key, value in obs.items():
                if key.startswith("S") and np.isfinite(value):
                    snr_values.append(value)
        rows.append({
            "seconds_of_day": epoch["seconds_of_day"],
            "sat_total": len(epoch["satellites"]),
            "pseudorange_sat_count": pseudo_count,
            "snr_min": float(np.min(snr_values)) if snr_values else np.nan,
            "snr_mean": float(np.mean(snr_values)) if snr_values else np.nan,
            "snr_max": float(np.max(snr_values)) if snr_values else np.nan,
            **{f"sat_{sys}": count for sys, count in sorted(sys_counter.items())},
        })
    return rows


def _write_epoch_summary(path, rows):
    if not rows:
        return
    fieldnames = ["seconds_of_day", "sat_total", "pseudorange_sat_count", "snr_min", "snr_mean", "snr_max"]
    extra = sorted({key for row in rows for key in row.keys() if key.startswith("sat_") and key != "sat_total"})
    fieldnames.extend(extra)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_epoch_summary(rows, outdir):
    t = np.asarray([row["seconds_of_day"] for row in rows], dtype=float)
    t = t - t[0]
    sat_total = np.asarray([row["sat_total"] for row in rows], dtype=float)
    pr_count = np.asarray([row["pseudorange_sat_count"] for row in rows], dtype=float)
    snr_mean = np.asarray([row["snr_mean"] for row in rows], dtype=float)

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    axes[0].plot(t, sat_total, label="total satellites")
    axes[0].plot(t, pr_count, label="pseudorange available")
    axes[0].set_ylabel("Satellite count")
    axes[0].legend()

    sys_keys = sorted({key for row in rows for key in row.keys() if key.startswith("sat_") and key != "sat_total"})
    for key in sys_keys:
        axes[1].plot(t, [row.get(key, 0) for row in rows], label=key.replace("sat_", ""))
    axes[1].set_ylabel("Count by constellation")
    axes[1].legend(ncol=4)

    axes[2].plot(t, snr_mean, label="mean SNR/CN0")
    axes[2].set_ylabel("SNR/CN0")
    axes[2].set_xlabel("Time since first GNSS epoch (s)")
    axes[2].legend()
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(outdir, "urban_nav_gnss_availability.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _write_report(path, imu_header, imu, ref_header, ref, obs_types, approx_xyz, epoch_rows):
    lines = []
    lines.append("[IMU]")
    lines.append(f"rows={imu.shape[0]}")
    lines.append(f"gps_week={imu[0, 1]:.0f}")
    lines.append(f"tow_start={imu[0, 2]:.9f}")
    lines.append(f"tow_end={imu[-1, 2]:.9f}")
    lines.append(f"duration={imu[-1, 2] - imu[0, 2]:.3f} s")
    lines.append("")
    lines.append("[REFERENCE]")
    lines.append(f"rows={ref.shape[0]}")
    lines.append(f"gps_week={ref[0, 1]:.0f}")
    lines.append(f"tow_start={ref[0, 2]:.9f}")
    lines.append(f"tow_end={ref[-1, 2]:.9f}")
    lines.append(f"duration={ref[-1, 2] - ref[0, 2]:.3f} s")
    lines.append("")
    lines.append("[RINEX_OBS]")
    if approx_xyz is not None:
        lines.append(f"approx_xyz={approx_xyz[0]:.4f},{approx_xyz[1]:.4f},{approx_xyz[2]:.4f}")
    lines.append(f"epochs={len(epoch_rows)}")
    if epoch_rows:
        lines.append(f"sod_start={epoch_rows[0]['seconds_of_day']:.9f}")
        lines.append(f"sod_end={epoch_rows[-1]['seconds_of_day']:.9f}")
        lines.append(f"duration={epoch_rows[-1]['seconds_of_day'] - epoch_rows[0]['seconds_of_day']:.3f} s")
        overlap_start = max(float(imu[0, 2]), float(ref[0, 2]), float(epoch_rows[0]["seconds_of_day"]))
        overlap_end = min(float(imu[-1, 2]), float(ref[-1, 2]), float(epoch_rows[-1]["seconds_of_day"]))
        lines.append(f"overlap_tow_start={overlap_start:.9f}")
        lines.append(f"overlap_tow_end={overlap_end:.9f}")
        lines.append(f"overlap_duration={max(0.0, overlap_end - overlap_start):.3f} s")
        sat_total = np.asarray([row["sat_total"] for row in epoch_rows], dtype=float)
        pr_count = np.asarray([row["pseudorange_sat_count"] for row in epoch_rows], dtype=float)
        snr_mean = np.asarray([row["snr_mean"] for row in epoch_rows], dtype=float)
        lines.append(f"sat_total_min_mean_max={np.min(sat_total):.0f},{np.mean(sat_total):.2f},{np.max(sat_total):.0f}")
        lines.append(f"pseudorange_count_min_mean_max={np.min(pr_count):.0f},{np.mean(pr_count):.2f},{np.max(pr_count):.0f}")
        lines.append(f"snr_mean_min_mean_max={np.nanmin(snr_mean):.2f},{np.nanmean(snr_mean):.2f},{np.nanmax(snr_mean):.2f}")
    lines.append("")
    lines.append("[OBS_TYPES]")
    for sys, types in sorted(obs_types.items()):
        lines.append(f"{sys}: {' '.join(types)}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Inspect UrbanNav raw GNSS/IMU/reference dataset.")
    parser.add_argument("--dataset-dir", default=os.path.join(PROJECT_DIR, "dataset"))
    parser.add_argument("--imu", default=None)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--obs", default=None)
    parser.add_argument("--outdir", default=os.path.join(PROJECT_DIR, "temp", "urban_nav_inspect"))
    args = parser.parse_args()

    dataset_dir = os.path.abspath(args.dataset_dir)
    imu_path = args.imu or os.path.join(dataset_dir, "IMU-Reference UrbanNav-HK-Data20190428", "imu.csv")
    ref_path = args.reference or os.path.join(dataset_dir, "IMU-Reference UrbanNav-HK-Data20190428", "reference.csv")
    obs_path = args.obs or os.path.join(dataset_dir, "rinex", "RINEX", "COM3_190428_124409.obs")
    os.makedirs(args.outdir, exist_ok=True)

    imu_header, imu = _load_csv_table(imu_path)
    ref_header, ref = _load_csv_table(ref_path)
    obs_types, approx_xyz, epochs = _parse_rinex_obs(obs_path)
    epoch_rows = _summarize_epochs(epochs)

    summary_csv = os.path.join(args.outdir, "urban_nav_gnss_epoch_summary.csv")
    report_txt = os.path.join(args.outdir, "urban_nav_dataset_report.txt")
    _write_epoch_summary(summary_csv, epoch_rows)
    plot_path = _plot_epoch_summary(epoch_rows, args.outdir)
    _write_report(report_txt, imu_header, imu, ref_header, ref, obs_types, approx_xyz, epoch_rows)

    print(f"[URBAN_NAV] wrote report: {report_txt}")
    print(f"[URBAN_NAV] wrote epoch summary: {summary_csv}")
    print(f"[URBAN_NAV] wrote plot: {plot_path}")


if __name__ == "__main__":
    main()
