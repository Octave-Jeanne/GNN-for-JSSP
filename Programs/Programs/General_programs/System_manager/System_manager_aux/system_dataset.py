import os
from tqdm import tqdm

from torch.utils.data import Dataset
from ...System.Build.build_system import build_system

class System_Dataset(Dataset):
    """
    Object used as a PyTorch compatible dataset of systems objects.

    This object is constrained to be compatible with PyTorch's framework. For more info see :
    https://pytorch.org/docs/stable/data.html#torch.utils.data.Dataset
    """

    def __init__(self, database_path, dataset_name):
        """
        - Initialize the Dataset-wise part

        - Build and store all the systems in database_path
        """
        super().__init__()

        # Iterate over the database path to build and store each simulation
        self.systems= []
        
        if os.path.isdir(database_path): 
            data_files_paths = os.listdir(database_path)
            progress_bar = tqdm(total = len(data_files_paths), desc=f'Building {dataset_name} dataset systems')
            for _, file_name in enumerate(data_files_paths):
                file_path = os.path.join(database_path, file_name)
                self.systems.append(build_system(file_path))
                progress_bar.update(1)

        else: 
            print(f'The direction :\n{database_path}\ndoes not exists.\n{dataset_name} dataset will be empty.')

    def __len__(self):
        """
        Mendatory method that needs to be overriden to define a valid PyTorch Dataset object.

        Returns the number of data in the dataset.
        """
        return len(self.systems)

    def __getitem__(self, idx):
        """
        Mendatory method that needs to be overriden to define a valid PyTorch Dataset object.

        Returns the data associated to the index "idx"

        Requirements :
        - "idx" must be an int
        """
        
        return self.systems[idx]