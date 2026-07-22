# TC_GNSS_INS

Clean tightly-coupled GNSS/INS workspace.

This repository is intentionally separated from the loose-coupled workspace. It keeps only the pieces needed for the tightly-coupled line:

- IMU file loading and INS mechanization
- GNSS preprocessing inspection
- RTKLIB/GraphGNSSLib-style pseudorange frontend
- GPS + BeiDou satellite observations
- elevation/SNR-based weighting
- Doppler-derived inter-epoch velocity products
- future TC-EKF and TC-MHE implementations

The following loose-coupled mechanisms are intentionally not migrated:

- GNSS-position update factors
- loose-coupled MHE manual residual weights
- outage, delay, OOSM, ZUPT experiment logic
- parameter scan scripts
- previous KF/MHE engine entry points
- generated result folders

## Layout

```text
config/                 Default tight-coupled configuration
data/                   Lightweight placeholders only; raw data stays external
outputs/                Runtime outputs
scripts/                Dataset/frontend inspection scripts
src/common/             Earth, rotation, angle, and common data types
src/fileio/             IMU file loading
src/ins/                INS state and mechanization
src/gnss/               GNSS measurements, residuals, satellite helpers, WLS
src/tc_ekf/             Tight-coupled EKF implementation target
src/tc_mhe/             Tight-coupled MHE implementation target
src/eval/               Evaluation utilities target
tools/                  GNSS preprocessing export tools
third_party/            GraphGNSSLib-modified RTKLIB dependencies
```

## Data

The required raw dataset and generated GNSS preprocessing products are stored in:

```text
data/
```

Configure dataset paths in:

```text
config/tc_gins.yaml
```

The default file points to the local copied UrbanNav data and local GNSS preprocessing outputs.

## Current Principle

The GNSS chain should be corrected first, then IMU should be connected. Avoid reintroducing loose-coupled residuals or manually tuned loose-coupled weights unless they are explicitly needed by a tightly-coupled model.
