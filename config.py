"""
Central path configuration.

All notebooks and scripts read their paths from here, so the code can be run
without editing individual files.

Set the data root once, either by exporting an environment variable

    export PRECIP_DATA_ROOT=/your/data/directory

or by creating a file `config_local.py` next to this one that overrides
individual entries, for example

    from pathlib import Path
    DATA_ROOT = Path("/scratch/precip")
    MPI_1DEG  = Path("/somewhere/else/mpi")

`config_local.py` is not tracked in git.

Expected layout under DATA_ROOT (see 01_preprocessing/README.md for how the
input fields are produced):

    DATA_ROOT/
      1degree/era5/               ERA5 predictors and precipitation at 1 deg
      1degree/gfdl/               GFDL-ESM4, regridded to 1 deg
      1degree/mpi/                MPI-ESM1-2-HR, regridded to 1 deg
      025degree/                  ERA5 precipitation at 0.25 deg
      models/                     model checkpoints (02_training)
      UNET_output/                regression model output (04_inference)
      QM_UNET/                    bias corrected output (03_bias_correction)
      DM/                         diffusion model output (04_inference)
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Root directory
# ---------------------------------------------------------------------------

DATA_ROOT = Path(os.environ.get("PRECIP_DATA_ROOT", "/path/to/data"))

# ---------------------------------------------------------------------------
# Input fields (output of 01_preprocessing)
# ---------------------------------------------------------------------------

INPUT_DATA = DATA_ROOT

ERA5_1DEG = INPUT_DATA / "1degree" / "era5"
ERA5_025DEG = INPUT_DATA / "025degree"
GFDL_HIST_1DEG = INPUT_DATA / "1degree" / "gfdl" / "gfdl_hist"
GFDL_SSP370_1DEG = INPUT_DATA / "1degree" / "gfdl" / "gfdl_ssp370"
MPI_HIST_1DEG = INPUT_DATA / "1degree" / "mpi" / "mpi_hist"
MPI_SSP370_1DEG = INPUT_DATA / "1degree" / "mpi" / "mpi_ssp370"

# ---------------------------------------------------------------------------
# Model checkpoints (02_training)
# ---------------------------------------------------------------------------

MODEL_ROOT = DATA_ROOT / "models"

DM_CHECKPOINTS = MODEL_ROOT / "DM_bs1_s1000"    # diffusion model
UNET_CHECKPOINTS = MODEL_ROOT / "unet_SHUM"     # regression model

# ---------------------------------------------------------------------------
# Regression model output (04_inference/unet_inference)
# ---------------------------------------------------------------------------

UNET_OUTPUT = DATA_ROOT / "UNET_output"

# ---------------------------------------------------------------------------
# Bias corrected output (03_bias_correction)
# ---------------------------------------------------------------------------

QM_OUTPUT = DATA_ROOT / "QM_UNET"

# ---------------------------------------------------------------------------
# Diffusion model output (04_inference/dm_inference)
#
# One directory per dataset. The directory names encode the sampling settings
# used for the paper: t1000 training noise steps, s25 or s100 sampling steps,
# e1100 model epoch.
# ---------------------------------------------------------------------------

DM_OUTPUT = DATA_ROOT / "DM"

DM_GFDL_HIST = DM_OUTPUT / "DM_historical"
DM_GFDL_SSP370 = DM_OUTPUT / "DM_ssp"
DM_MPI_HIST = DM_OUTPUT / "MPI_historical"
DM_MPI_SSP370 = DM_OUTPUT / "MPI_ssp370"
DM_ERA5_VALID = DM_OUTPUT / "era5_valid"

DM_ENSEMBLE = DM_OUTPUT / "DM_ensemble"     # ensemble members, spread-skill
PSD_OUTPUT = DM_OUTPUT / "PSD_DM"           # precomputed spectral densities
CRPS_OUTPUT = DM_OUTPUT / "crps"            # precomputed CRPS fields

# ---------------------------------------------------------------------------
# Precomputed percentile thresholds (05_evaluation)
# ---------------------------------------------------------------------------

THRESHOLD_DIR = DATA_ROOT / "thresholds"

# ---------------------------------------------------------------------------
# Reference grid
#
# A single ERA5 file, read only for its latitude/longitude coordinates when
# plotting. Any ERA5 file on the native 0.25 degree grid will do.
# ---------------------------------------------------------------------------

ERA5_GRID_FILE = ERA5_025DEG / "era5_reference_grid.nc"

# ---------------------------------------------------------------------------
# Local overrides (not tracked in git)
# ---------------------------------------------------------------------------

try:
    from config_local import *  # noqa: F401,F403
except ImportError:
    pass
