# pyrtklib GNSS preprocessing export

This is the primary tightly-coupled GNSS preprocessing route for this branch.
It avoids the ROS/catkin dependency by calling RTKLIB through `pyrtklib` and
exporting CSV files consumed by the Python EKF/MHE code.

## Command

From `C:\Master\MHE\TC_GNSS_INS`:

```powershell
py -3.12 .\scripts\export_pyrtklib_preprocessed_gnss.py
python .\scripts\inspect_rtklib_preprocess_export.py --export-dir ..\MHE_GINS_py_TC\esMHE_TC\dataset\gnss_preprocessed --out .\outputs\inspect_report.txt
```

## Outputs

The exporter writes:

- `gnss_raw.csv`
- `doppler_velocity.csv`
- `pyrtklib_export_summary.txt`

`gnss_raw.csv` contains one row per satellite observation with:

- GPS/BDS system and PRN
- raw and corrected pseudorange
- satellite ECEF position/velocity
- satellite clock and clock drift
- ionosphere/troposphere corrections
- elevation, azimuth, SNR
- receiver ECEF approximation used for elevation/tropo computation

`doppler_velocity.csv` contains one row per GNSS epoch with a Doppler-derived
ECEF velocity estimate.  Before using it as a factor, check outliers by
`doppler_res_norm`, covariance, and speed magnitude.

## Notes

On this Windows machine `pyrtklib` is available in Python 3.12, while the main
estimator may still run in the existing conda environment.  This is intentional:
run preprocessing once with `py -3.12`, then run EKF/MHE normally from the
generated CSV files.
