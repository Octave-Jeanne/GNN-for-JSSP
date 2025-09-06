import yaml

from .Train_setup_aux.save_setup import save_setup
from ..Train_aux.Train_setup_aux.loss_setup import loss_setup
from .Train_setup_aux.optimization_setup import optimization_setup


def train_setup(train_config_path, simulation_runner, experiment_name):
    with open(train_config_path, 'r') as train_config_file:
        train_config = yaml.safe_load(train_config_file)
    
    # Build the loss
    loss = loss_setup(config = train_config['loss'])
    
    # Build the optimizer
    optimization_configurator = optimization_setup(train_config['optimization_config'])

    # Prepare the runner for training based on the loss and the optimizer
    simulation_runner.prepare_for_train(loss = loss,
                                        optimization_configurator = optimization_configurator)

    # Build the lightning's save callback objects to save the model on specific events of the "Train" phase
    save_callbacks = save_setup(train_config['save'], experiment_name)

    # Get the max_epoch parameter
    max_epochs = train_config["max_epochs"]


    return simulation_runner, save_callbacks, max_epochs


    

    



    