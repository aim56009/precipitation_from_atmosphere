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




                                                 ############### ERA5 data DM training - full days ###############
h = 720

class Dataloaders_large(data.Dataset): # was just Dataset
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 14000),
            "valid": (14000, 14976),
            "test": (0, 8),
            "first30y": (0, 10950),
            "first40y": (0, 14600),
            "all": (0, 14976),
        }
        self.era5_path = str(cfg.ERA5_025DEG / "era5_tp_1980_2020_0_25_google_rmv_day_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['tp']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values
        era5_array = era5_array[:h]

        return torch.tensor(era5_array).unsqueeze(0)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5.time.values)

    def collate_fn(self, batch):
        return torch.stack(batch)
        
    def inverse_dwd_trafo(self, transformed_data):
        mean=0.3549678624
        std= 0.3890451193
        min_value=-0.9125063419
        max_value= 6.460234165
            
        x = transformed_data
        x = (x + 1) / 2
        x = x * (max_value - min_value) + min_value
        x *= std
        x += mean
        x = 10 ** x
        x -=1
        return x


h_small = 180
w_small = 360

class Dataloaders_small(data.Dataset):
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 14000),
            "valid": (14000, 14976),
            "test": (0, 8),
            "all": (0, 14976),
        }
        self.era5_path = str(cfg.ERA5_1DEG / "era5_tp_1980_2020_1d_google_rmv_day_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['tp']
        era5 = era5.isel(time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(time=index)
        era5_array = era5_slice.values[:h_small]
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



                                                 ############### ERA5 data UNET training - remove day  '2009-07-14’. ###############

class PR_1d_ERA5(data.Dataset):
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 14000),
            "valid": (14000, 14800),
            "test": (0, 8),
            "all": (0, 14800),
        }
        self.era5_path = str(cfg.ERA5_1DEG / "era5_tp_1980_2020_1d_google_rmv_day_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['tp']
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
        ### print("not including day '2009-07-14’ ") ###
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



class SLP10m_1d_ERA5(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 14000),
            "valid": (14000, 14800),
            "test": (0, 8),
            "all": (0, 14800),
        }
        self.era5_path = str(cfg.ERA5_1DEG / "era5_slp_1980_2020_1d_google_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['slp']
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
        ### print("not including day '2009-07-14’ ") ###       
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



class U10m_1d_ERA5(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 14000),
            "valid": (14000, 14800),
            "test": (0, 8),
            "all": (0, 14800),
        }
        self.era5_path = str(cfg.ERA5_1DEG / "era5_u10_1980_2020_1d_google_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['u10']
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
        ### print("not including day '2009-07-14’ ") ###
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


class V10m_1d_ERA5(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 14000),
            "valid": (14000, 14800), #not the full 2020 in google data
            "test": (0, 8),
            "all": (0, 14800),
        }
        self.era5_path = str(cfg.ERA5_1DEG / "era5_v10_1980_2020_1d_google_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['v10']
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
        ### print("not including day '2009-07-14’ ") ###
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



class SHUM850_1d_ERA5(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 14000),
            "valid": (14000, 14800), # available util 14976 but google u,v,slp data is not avaiable for full 2020
            "test": (0, 8),
            "all": (0, 14800),
        }
        self.era5_path = str(cfg.ERA5_1DEG / "era5_hus_1980_2020_1d_processed.nc")
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = xr.open_dataset(self.era5_path)['q']
        era5 = era5.isel(valid_time=slice(self.splits[self.stage][0], self.splits[self.stage][1]))
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5.isel(valid_time=index)
        era5_array = era5_slice.values[:,:h_small, :]
        return torch.tensor(era5_array)

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        ### print("not including day '2009-07-14’ ") ###
        return len(self.era5.valid_time.values)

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

############################    GFDL   data    ############################


h_small = 180
w_small = 360

class GFDL_shum850_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
        }
        self.era5_path = str(cfg.GFDL_HIST_1DEG / "gfdl_historical_hus850_1970_2014_1d_processed.nc")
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
        era5_array = era5_slice.values[:h_small, :w_small]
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
        
        
        
class GFDL_V10m_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
        }
        self.era5_path = str(cfg.GFDL_HIST_1DEG / "gfdl_historical_v10_1970_2014_1d_processed.nc")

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




class GFDL_U10m_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
        }
        self.era5_path = str(cfg.GFDL_HIST_1DEG / "gfdl_historical_u10_1970_2014_1d_processed.nc")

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

        

class GFDL_SLP10m_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
        }
        self.era5_path = str(cfg.GFDL_HIST_1DEG / "gfdl_historical_slp_1970_2014_1d_processed.nc")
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


class GFDL_PR_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
            "first25y": (0, 9450),
            "first30y": (0, 10950),
            "first40y": (0, 14600),
            "last25y": (6975, 16425),
        }
        self.era5_path = str(cfg.GFDL_HIST_1DEG / "gfdl_historical_pr_1970_2014_1d_processed.nc")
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

        
        
        
        
        
      #############       load unet regressed GFDL ##################
    
    
    
    
              #############       Load ANY torch dataset ##################
class load_dataset(data.Dataset):
    def __init__(self, stage, path, batch_size=1,):
        self.splits = {
            "train":  (0, 14000),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all":  (0, 16425),
            "ssp370":  (0, 31390),
            "last10y":  (27740, 31390),
            "first25y": (0, 9450),
            "first30y": (0, 10950),
            "first40y": (0, 14600),
            "last25yssp": (21900, 31350),
            "last25yhist": (6975, 16425),
        }
        self.era5_path = path
        self.stage = stage
        self.era5 = None
        self.batch_size = batch_size

    def load_era5_data(self):
        era5 = torch.load(self.era5_path, weights_only=True)
        era5 = era5[self.splits[self.stage][0]: self.splits[self.stage][1]]
        return era5

    def __getitem__(self, index):
        if self.era5 is None:
            self.era5 = self.load_era5_data()

        era5_slice = self.era5[index]
        era5_array = era5_slice
        return era5_array

    def __len__(self):
        if self.era5 is None:
            self.era5 = self.load_era5_data()
        return len(self.era5)

    def collate_fn(self, batch):
        return torch.stack(batch)
    
    
  
    
from torch.utils.data import Dataset
import os

class CustomDataset(Dataset):
    def __init__(self, folder_path, 
                 n_files=3, 
                 mode='last',
                 max_items=None):
        """
        Initialize the dataset by loading only a subset of files
        and optionally limiting the total number of items (e.g. years).

        Args:
            folder_path (str): Path to the folder containing .pth files.
            n_files (int): How many files to load from the folder 
                           (ignored if mode='all').
            mode (str): 'first', 'last', or 'all'.
            max_items (int): If not None, limit the total number of data points
                             from the selected files to at most this value.
        """
        self.folder_path = folder_path
        self.max_items = max_items

        # Gather all .pth files
        all_file_names = [
            f for f in os.listdir(folder_path) if f.endswith('.pth')
        ]
        
        # Sort the file names so "first" or "last" is consistent/predictable
        all_file_names.sort()

        # Select files based on the mode
        if mode == 'first':
            selected_file_names = all_file_names[:n_files]
        elif mode == 'last':
            selected_file_names = all_file_names[-n_files:]
        elif mode == 'all':
            selected_file_names = all_file_names  # Load all files
        else:
            raise ValueError("mode must be 'first', 'last', or 'all'.")

        # Convert file names to full paths
        self.file_paths = [os.path.join(folder_path, f) for f in selected_file_names]
        
        # Calculate how many items are in each file (and handle partial if needed)
        self.element_counts = self._calculate_element_counts()

        # Create the cumulative sums for indexing
        self.cumulative_counts = self._calculate_cumulative_counts()
        
        # Placeholders for caching loaded files
        self.current_file_data = None
        self.current_file_index = -1

    def _calculate_element_counts(self):
        """
        Calculate the number of elements in each of the selected files,
        optionally respecting self.max_items to limit total.

        Returns:
            list[int]: A list with the number of elements in each file 
                       (possibly reduced for the last partial file if max_items is set).
        """
        element_counts = []
        total_so_far = 0
        
        for file_path in self.file_paths:
            data = torch.load(file_path, weights_only=True)
            num_in_file = len(data)

            if self.max_items is not None:
                # How many items can we still load without exceeding max_items?
                can_take = self.max_items - total_so_far
                if can_take <= 0:
                    # We already have enough items; stop loading more files
                    break
                elif can_take < num_in_file:
                    # Need only a partial chunk from this file
                    element_counts.append(can_take)
                    total_so_far += can_take
                    break  # Stop after partial
                else:
                    # We can take the whole file
                    element_counts.append(num_in_file)
                    total_so_far += num_in_file
            else:
                # No max limit, take entire file
                element_counts.append(num_in_file)
        
        return element_counts

    def _calculate_cumulative_counts(self):
        """
        Compute cumulative sums of element counts to determine file boundaries.

        Returns:
            list[int]: Cumulative boundary indices for each file.
        """
        cumulative = [0]
        for count in self.element_counts:
            cumulative.append(cumulative[-1] + count)
        return cumulative

    def _load_file(self, file_index):
        """
        Load data from the specified file index if it's not already loaded.

        Args:
            file_index (int): Index of the file to load.

        Returns:
            Any: Data from the loaded file.
        """
        if self.current_file_index != file_index:
            file_path = self.file_paths[file_index]
            self.current_file_data = torch.load(file_path, weights_only=True)
            self.current_file_index = file_index
        return self.current_file_data

    def __getitem__(self, index):
        """
        Get the item at the specified index.

        Args:
            index (int): Index of the data item.

        Returns:
            Any: The data item at the specified index.
        """
        # Determine which file contains the `index`
        for file_index, (start, end) in enumerate(zip(self.cumulative_counts[:-1], 
                                                      self.cumulative_counts[1:])):
            if start <= index < end:
                # Load the file data
                file_data = self._load_file(file_index)
                local_index = index - start
                return file_data[local_index]
        
        raise IndexError("Index out of range")

    def __len__(self):
        """
        Return the total number of items in the dataset.

        Returns:
            int: Total number of items in the dataset.
        """
        return self.cumulative_counts[-1]











##############################  LOAD MPI Data   ########################################

class MPI_V10m_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
        }
        #self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_v10_1970_2014_1d_processed.nc")
        self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_v10_historical_1970_2014_1d_processed.nc")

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




class MPI_U10m_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
        }
        #self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_u10_1970_2014_1d_processed.nc")
        self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_u10_historical_1970_2014_1d_processed.nc")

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
    
class MPI_SLP_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
        }
        #self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_slp_1970_2014_1d_processed.nc")
        self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_slp_historical_1970_2014_1d_processed.nc")
        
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
    


class MPI_shum850_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
        }
        #self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_hus850_1970_2014_1d_processed.nc")
        self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_hus850_historical_1970_2014_1d_processed.nc")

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
        
        

class MPI_PR_1d(data.Dataset):
    ### 1970-01-01 - 2014-12-31 ###
    def __init__(self, stage, batch_size=1):
        self.splits = {
            "train":  (0, 16425),
            "valid": (14000, 16425),
            "test": (0, 8),
            "all": (0, 16425),
            "first25y": (0, 9450),
            "first30y": (0, 10950),
            "first40y": (0, 14600),
            "last25y": (6975, 16425),
        }
        #self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_pr_1970_2014_1d_processed.nc")
        self.era5_path = str(cfg.MPI_HIST_1DEG / "mpi_pr_historical_1970_2014_1d_processed.nc")
        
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