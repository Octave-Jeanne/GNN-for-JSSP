import lightning as L
from torch.utils.data import DataLoader
import os
import multiprocessing as mp

from .System_manager_aux.collate_function import collate_function
from .System_manager_aux.system_dataset import System_Dataset


class System_manager(L.LightningDataModule):
    """
    Object used to store and assign simulations

    This object is constrained to be compatible with PyTorch Lightning's framework. For more info see :
    https://lightning.ai/docs/pytorch/stable/data/datamodule.html
    """

    def __init__(self, train_database_path = 'No direction given', batch_size = 1, val_database_path= 'No direction given', test_database_path = 'No direction given', shuffle = True):
        """
        - Initialize the L.LightningDataModule-wise part
        - Store the path to the different datasets
        - Store the batch_size argument
        - Check if the hardware is compatible with PyTorch's parallel computation framework.
        If so, check how many cpu can be assigned.

        Requirements :
        - "train_database_path" must be a string corresponding to the path to the train database
        - "val_database_path" must be a string
        - "test_database_path" must be a string
        - "batch_size" must be an int
        """

        super().__init__()
        self.train_database_path = train_database_path
        self.val_database_path = val_database_path
        self.test_database_path = test_database_path
        self.batch_size = batch_size
        self.shuffle = shuffle

        # "spawn"-based exploitation software are not compatible with PyTorch's parallel computing framework.
        if mp.get_start_method()=='spawn':
            self.available_cpu_number = 0
        
        else:
            # Take as much available cpu as possible
            self.available_cpu_number = os.cpu_count()-1


    def setup(self, stage):
        """
        L.LightningModule method that is called once at the beginning of each stage (training or inference).

        Builds all the datasets needed to perform the stage.

        Requirements :
        - stage must be a string between :
            -"fit"
            -"test"

        """

        # Only the train and validation sets are required to perform the train stage ("fit")
        if stage == "fit":
            self.train_set = System_Dataset(database_path = self.train_database_path,
                                             dataset_name = 'Train')
            
            self.val_set = System_Dataset(database_path = self.val_database_path,
                                            dataset_name = 'Validation')

        if stage == "test":
            self.test_set = System_Dataset(database_path = self.test_database_path,
                                            dataset_name = 'Test')
 
    def train_dataloader(self):
        """
        L.LightningModule method that is called once at the beginning of each train epoch.

        Returns a PyTorch dataloader wrapping the train dataset.
        """
        return DataLoader(self.train_set, 
                          batch_size = self.batch_size, 
                          num_workers = self.available_cpu_number,                  
                          collate_fn = collate_function,
                          shuffle = self.shuffle
                          )

    def val_dataloader(self):
        """
        L.LightningModule method that is called once at the beginning of each train epoch.

        Returns a PyTorch dataloader wrapping the validation dataset.
        """
        return DataLoader(self.val_set, 
                          batch_size = self.batch_size, 
                          num_workers = self.available_cpu_number,
                          collate_fn = collate_function,
                          shuffle = False
                          )

    def test_dataloader(self):
        """
        L.LightningModule method that is called once at the beginning of each test epoch.

        Returns a PyTorch dataloader wrapping the train dataset.
        """
        return DataLoader(self.test_set, 
                          batch_size = 1, 
                          num_workers = self.available_cpu_number,
                          collate_fn = collate_function,
                          shuffle = False
                          )