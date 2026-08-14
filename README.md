Code for

> **Generating realistic global precipitation fields from modelled atmospheric circulation**
> Michael Aich, Sebastian Bathiany, Philipp Hess, Yu Huang, Niklas Boers
> Climate Dynamics (2026)
> https://doi.org/10.1007/s00382-026-08239-4

A two-stage framework that generates high-resolution (0.25°) daily
precipitation fields from coarse atmospheric variables:

1. a deterministic **regression model** maps 1° circulation variables
   (specific humidity, zonal and meridional wind, mean sea level pressure) to
   1° precipitation,
2. a conditional **diffusion model** downscales that 1° field to 0.25°.

Between the two stages, quantile delta mapping removes the bias of the Earth
system model input. The framework is trained on ERA5 and applied to
GFDL-ESM4 and MPI-ESM1-2-HR, historical and SSP3-7.0.



## Setup

```bash
pip install -r requirements.txt
export PRECIP_DATA_ROOT=/your/data/directory
```

All paths are derived from this in `config.py`.


**Code archive**:

> https://doi.org/10.5281/zenodo.21935443

**Trained model weights**:

> https://doi.org/10.5281/zenodo.21935616


## Attribution

The code in `src/` builds on:

- [lucidrains/imagen-pytorch](https://github.com/lucidrains/imagen-pytorch) (MIT)
  for the diffusion model architecture,
- [Janspiry/Palette-Image-to-Image-Diffusion-Models](https://github.com/Janspiry/Palette-Image-to-Image-Diffusion-Models) (MIT).


## Citation

```bibtex
@article{aich2026generating,
  title={Generating realistic global precipitation fields from modelled atmospheric circulation},
  author={Aich, Michael and Bathiany, Sebastian and Hess, Philipp and Huang, Yu and Boers, Niklas},
  journal={Climate Dynamics},
  volume={64},
  number={8},
  pages={365},
  year={2026},
  publisher={Springer}
}
```