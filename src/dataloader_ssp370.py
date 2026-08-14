import config as cfg
import xarray as xr
import numpy as np
import torch
import matplotlib.pyplot as plt
import torch
from torch.utils import data
from skimage.transform import rescale
from scipy.ndimage import convolve
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image



h_small = 180
w_small = 360


class ssp370_GFDL_shum850_1d(data.Dataset):
    ### 2070-01-01 - 2094-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
        }
        self.era5_path = str(cfg.GFDL_SSP370_1DEG / "gfdl_hus850_ssp370_2015_2100_1d_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['hus850']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:180, :360]
        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean=0.006037245039
            std=0.004095027223
            min_value=-1.474181533
            max_value= 3.764173508
                
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            return x
        
        
        
        
class ssp370_GFDL_SLP_1d(data.Dataset):
    ### 2070-01-01 - 2094-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
        }
        self.era5_path = str(cfg.GFDL_SSP370_1DEG / "gfdl_slp_ssp370_2015_2100_1d_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['psl']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:180, :360]
        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean=101139.5781
            std= 1099.2146
            min_value=-8.438368797
            max_value= 5.619802952
                
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            return x
        
        
class ssp370_GFDL_U10m_1d(data.Dataset):
    ### 2070-01-01 - 2094-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
        }
        self.era5_path = str(cfg.GFDL_SSP370_1DEG / "gfdl_u10_ssp370_2015_2100_1d_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['uas']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:180, :360]
        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean=-0.368344903
            std= 5.201966286
            min_value=-6.70052433
            max_value= 5.657571316
                
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            return x
        
        
class ssp370_GFDL_V10m_1d(data.Dataset):
    ### 2070-01-01 - 2094-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
        }
        self.era5_path = str(cfg.GFDL_SSP370_1DEG / "gfdl_v10_ssp370_2015_2100_1d_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['vas']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:180, :360]
        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean=0.1782193035
            std=4.085576534
            min_value=-7.893171787
            max_value= 9.23273468
                
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            return x
        
        
class ssp370_GFDL_PR_1d(data.Dataset):
    ### 2070-01-01 - 2094-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
            "ssp370": (0, 31390), ###needed for trend computation
            "last10y": (27740, 31390),
            "first25y": (0, 9450),
            "last25yssp": (21900, 31350),
        }
        self.era5_path = str(cfg.GFDL_SSP370_1DEG / "gfdl_pr_ssp370_2015_2100_1d_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['pr']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:180, :360]
        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean=0.3546478748
            std= 0.3889083266
            min_value=-0.9120049477
            max_value= 6.439759254
            
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            x = 10 ** x
            x -=1
            return x
    







##############################  LOAD MPI Data   ########################################




class ssp370_MPI_V10m_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
        }
        self.era5_path = str(cfg.MPI_SSP370_1DEG / "mpi_v10_ssp370_2015_2100_1d_processed.nc")

        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['vas']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:h_small, :w_small]
        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean=0.1782193035
            std=4.085576534
            min_value=-7.893171787
            max_value= 9.23273468
                
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            return x




class ssp370_MPI_U10m_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
        }
        self.era5_path = str(cfg.MPI_SSP370_1DEG / "mpi_u10_ssp370_2015_2100_1d_processed.nc")

        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['uas']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:h_small, :w_small]
        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean=-0.368344903
            std= 5.201966286
            min_value=-6.70052433
            max_value= 5.657571316
                
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            return x
    


class ssp370_MPI_SLP_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
        }
        self.era5_path = str(cfg.MPI_SSP370_1DEG / "mpi_slp_ssp370_2015_2100_1d_processed.nc")
        
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['psl']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:h_small, :w_small]
        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean=101139.5781
            std= 1099.2146
            min_value=-8.438368797
            max_value= 5.619802952
                
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            return x
    


class ssp370_MPI_shum850_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
        }
        self.era5_path = str(cfg.MPI_SSP370_1DEG / "mpi_hus850_ssp370_2015_2100_1d_processed.nc")

        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['hus']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:, :h_small, :w_small]
        return torch.tensor(era5_array)#.unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean=0.006037245039
            std=0.004095027223
            min_value=-1.474181533
            max_value= 3.764173508

                
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            return x
        
        

class ssp370_MPI_PR_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "2080_2100":  (0, 7300),
            "2015_2080": (0, 24090),
            "all": (0, 31390),
            "ssp370": (0, 31390), ##needed for trend computation
            "last10y": (27740, 31390),
            "first25y": (0, 9450),
            "last25yssp": (21900, 31350),
        }
        self.era5_path = str(cfg.MPI_SSP370_1DEG / "mpi_pr_ssp370_2015_2100_1d_processed.nc")
        
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['pr']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:h_small, :]
        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)

    def inverse_dwd_trafo(self, transformed_data):
            mean= 0.3546478748
            std= 0.3889083266
            min_value=-0.9120049477
            max_value= 6.439759254

                
            x = transformed_data
            x = (x + 1) / 2
            x = x * (max_value - min_value) + min_value
            x *= std
            x += mean
            x = 10 ** x
            x -=1
            return x