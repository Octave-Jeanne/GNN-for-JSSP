import lightning as L

from ..Setup.setup import setup
from .Train_aux.logger_setup import logger_setup
from .Train_aux.train_setup import train_setup

def train(simulation_run_config_path, train_config_path, logger_config_path):
    """
    Run a "Train" phase based on "simulation_run_config_path" and "train_config_path"

    Requirements :
    - "simulation_run_config_path" must be a sting corresponding to the path to a simulation config file.
    - "train_config_path" must be a sting corresponding to the path to a train config file.
    - "logger_config_path" must be a sting corresponding to the path to a logger config file.
    """

    # Build the simulation runner and the simulation manager
    system_manager, simulation_runner = setup(simulation_run_config_path)

    # Prepare the logging of the "Train" phase metrics
    use_logger, logger = logger_setup(logger_config_path)

    # Prepare the simulation runner for training according to the train_config and get the trainer related 
    # train config parameters. 
    simulation_runner, save_callbacks, max_epochs = train_setup(train_config_path, simulation_runner, experiment_name = logger.experiment.name)

    

    # Build the lightning trainer to do the training under lightning's framework
    if use_logger:
        trainer = L.Trainer(logger = logger,
                            log_every_n_steps = 1,
                            check_val_every_n_epoch = 1,
                            callbacks = save_callbacks,
                            max_epochs = max_epochs,
                            num_sanity_val_steps = 0)
    
    else:
        trainer = L.Trainer(log_every_n_steps = 1,
                            check_val_every_n_epoch = 1,
                            callbacks = save_callbacks,
                            max_epochs = max_epochs,
                            num_sanity_val_steps = 0)
    

    # Do the training
    trainer.fit(model = simulation_runner,
                datamodule = system_manager)
