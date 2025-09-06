import yaml
import os
from tqdm import tqdm

from .generate_data import generate_data

def generate_database(train_folder_path, train_data_number, validation_folder_path, validation_data_number):
    """
    Generate the Train and Validation database at the specified directory and with the specified amont of data.

    Requirements :
    - "train_folder_path" must be a string corresponding to a valid path.
    - "train_data_number" must be an int.
    - "validation_folder_path" must be a string corresponding to a valid path.
    - "validation_data_number" must be an int.
    """

    # Make sure the database path are created.
    os.makedirs(train_folder_path, exist_ok = True)
    os.makedirs(validation_folder_path, exist_ok = True)

    # Generate the train database by iterating over the specified amont of data.
    for data_index in tqdm(range(train_data_number), desc=f'Generating the Train database'):

        # Generate one data
        data = generate_data(data_index)

        # Save the data as a .yaml config file.
        data_file_name = f'data_{data_index}.yaml'
        data_file_path = os.path.join(train_folder_path, data_file_name)
        with open(data_file_path, 'w') as data_file:
            yaml.safe_dump(data, data_file, default_flow_style=False)

    # Generate the validation database by iterating over the specified amont of data.
    for data_index in tqdm(range(validation_data_number), desc=f'Generating the Validation database'):

        # Generate one data
        data = generate_data(data_index)

        # Save the data as a .yaml config file.
        data_file_name = f'data_{data_index}.yaml'
        data_file_path = os.path.join(validation_folder_path, data_file_name)
        with open(data_file_path, 'w') as data_file:
            yaml.safe_dump(data, data_file, default_flow_style=False)


