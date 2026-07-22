# RTKLIB GNSS Preprocess Export

This stage adapts the GraphGNSSLib-modified RTKLIB preprocessing chain for the
Python TC estimator.  The estimator should consume RTKLIB-preprocessed GNSS
measurements instead of recomputing satellite products in Python.

## Source

The vendored RTKLIB source is:

```text
third_party/GraphGNSSLib_RTKLIB
```

It comes from the official GraphGNSSLib package.  The public include directory
needed by the modified RTKLIB source is preserved at:

```text
third_party/include
```

The custom GraphGNSSLib ROS message package used by the modified RTKLIB source
is preserved at:

```text
third_party/nlosExclusion
```

## Export Trigger

The copied `pntpos.cpp` keeps the original GraphGNSSLib ROS publishing behavior.
Additionally, it now writes CSV files only when this environment variable is set:

```powershell
$env:ESMHE_RTKLIB_EXPORT_DIR = "C:\Master\MHE\TC_GNSS_INS\outputs\gnss_preprocessed"
```

When enabled, RTKLIB writes:

```text
gnss_raw.csv
doppler_velocity.csv
```

## `gnss_raw.csv`

Each row is one satellite observation after RTKLIB preprocessing:

```text
week,tow,sys,prn,total_sv,
pseudorange_corr_m,pseudorange_raw_m,carrier_phase_cycle,lambda_m,
snr_dbhz,elevation_deg,azimuth_deg,iono_m,trop_m,sat_clk_m,
sat_x_m,sat_y_m,sat_z_m,visible
```

The corrected pseudorange follows the GraphGNSSLib-modified RTKLIB logic:

```text
pseudorange_corr_m = prange(...) + sat_clk_m - iono_m - trop_m
```

This is the pseudorange quantity expected by the GraphGNSSLib pseudorange
factor.

## `doppler_velocity.csv`

Each row is one GNSS epoch Doppler-derived ECEF velocity:

```text
week,tow,vx_ecef_mps,vy_ecef_mps,vz_ecef_mps,cov_x,cov_y,cov_z,doppler_res_norm
```

This matches the GraphGNSSLib Doppler factor convention:

```text
(p_{k+1} - p_k) / dt ~= v_doppler_ecef
```

## Inspection

First prepare a temporary GraphGNSSLib/catkin workspace from the current repo:

```powershell
python .\scripts\prepare_rtklib_export_catkin.py
```

The generated workspace is:

```text
temp/rtklib_export_catkin
```

Build it inside a ROS/catkin environment:

```bash
cd /path/to/TC_GNSS_INS/temp/rtklib_export_catkin
catkin_make
```

Then run the exporter:

```bash
mkdir -p /path/to/TC_GNSS_INS/outputs/gnss_preprocessed
export ESMHE_RTKLIB_EXPORT_DIR=/path/to/TC_GNSS_INS/outputs/gnss_preprocessed
source devel/setup.bash
rosrun global_fusion rtklib_preprocess_export_node \
  /path/to/dataset/rinex/RINEX/COM3_190428_124409.obs \
  /path/to/dataset/rinex/RINEX/hksc1180.19o \
  /path/to/dataset/rinex/RINEX/hksc1180.19b \
  /path/to/dataset/rinex/RINEX/hksc1180.19n \
  /path/to/TC_GNSS_INS/outputs/gnss_preprocessed/rtklib_output.pos
```

After CSV export, run:

```powershell
python .\scripts\inspect_rtklib_preprocess_export.py `
  --export-dir .\outputs\gnss_preprocessed `
  --out .\outputs\gnss_preprocessed\preprocess_report.txt
```

The report checks:

- GPS/BDS satellite counts
- satellites per epoch
- elevation and SNR ranges
- satellite ECEF position norm
- corrected-minus-raw pseudorange
- satellite clock correction
- ionosphere and troposphere corrections
- Doppler-derived ECEF speed and covariance

## Stage 1 Pass Criteria

Before connecting EKF/MHE:

- GPS and BeiDou satellites should both appear.
- Elevation should respect the 15 degree mask.
- Satellite position norm should be about `2e7` to `3e7` meters.
- Corrected-minus-raw pseudorange should be physically reasonable, not a
  systematic huge offset.
- Doppler speed should match vehicle-scale motion, not tens or hundreds of m/s
  for long periods.
