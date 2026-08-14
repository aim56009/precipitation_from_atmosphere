# Preprocessing

CDO scripts that turn raw ERA5 and CMIP6 fields into the `*_processed.nc` files
read by `src/dataloader_sr_global.py` and `src/dataloader_ssp370.py`.

| Script | |
|---|---|
| `preprocess_era5_pr.sh` | ERA5 precipitation - computes the statistics |
| `preprocess_era5_circulation.sh` | ERA5 circulation variables - computes the statistics |
| `preprocess_esm_pr.sh` | GFDL / MPI precipitation - reuses the ERA5 statistics |
| `preprocess_esm_circulation.sh` | GFDL / MPI circulation variables - reuses the ERA5 statistics |
| `grid_1deg.txt` | CDO description of the 1x1 degree target grid |

Every script reads `in.nc` and writes `out.nc`. Run one per variable and
dataset, then rename the output to the `*_processed.nc` name expected by the
dataloader. See the header of each script for details.

The same values are set in `src/dataloader_sr_global.py` for the inverse transform, so change them in
both places.