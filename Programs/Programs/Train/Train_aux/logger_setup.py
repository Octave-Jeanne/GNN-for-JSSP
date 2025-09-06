import yaml
import os

from pytorch_lightning.loggers import WandbLogger
 

def logger_setup(logger_config_path):
    """
    Returns the logger specified in "logger_config_path"
    """

    # Load the logger config
    with open(logger_config_path, 'r') as logger_config_file:
        logger_config = yaml.safe_load(logger_config_file)
    
    # Build the logger as a lightning WandbLogger if the config says so
    if logger_config.get("use_wandb", False):
        use_logger = True
        os.environ["WANDB_API_KEY"] = logger_config['wandb_key']
        logger = WandbLogger(project = logger_config['project_name'])
    
    ######################################################################
    # Put all other logger building codes here
    ######################################################################

    # If no logger is specified then don't use a logger. (It may cause errors within the lighting framework.
    # To solve it remove all logging related line in the simulation_runner module)
    else:
        use_logger = False
        logger = None
    
    return use_logger, logger
