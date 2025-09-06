from lightning.pytorch.callbacks import ModelCheckpoint
import os

def save_setup(save_config, experiment_name):
    """
    Returns lightning callbacks object that will be used to save the agent's parametric configuration at given times
    """

    # Create the saves folder if it does not already exist
    model_saves_folder_path = save_config['model_saves_folder_path']

    if save_config['specific_saves_folder_name'] == 'wandb_experiment_name':
        model_saves_folder_path = os.path.join(model_saves_folder_path, experiment_name)
    
    else:
        model_saves_folder_path = os.path.join(model_saves_folder_path, save_config['specific_saves_folder_name'])

    os.makedirs(model_saves_folder_path, exist_ok = True)



    # Create the saves callbacks
    save_callbacks = []

    # Save the agent with the best validation performances
    if save_config.get("save_best_validation_performance", False):
        save_callbacks.append(ModelCheckpoint(
                        monitor = f'Validation {save_config.get("save_metric", "loss")}',                              # Metric to monitor
                        mode = save_config.get('mode', 'min'),                                             # Save the best model (minimize train_loss)
                        save_top_k = 1,                                           # Only keep the best model
                        filename = "best_val_loss_agent",                         # Name of the checkpoint file
                        dirpath = model_saves_folder_path))
        
    # Save the agent with the best train performances
    if save_config.get("save_best_train_performance", False):
        save_callbacks.append(ModelCheckpoint(
                        monitor = f'Train {save_config.get("save_metric", "loss")}',                                   # Metric to monitor
                        mode = save_config.get('mode', 'min'),                                             # Save the best model (minimize train_loss)
                        save_top_k=1,                                           # Only keep the best model
                        filename = "best_train_loss_agent",                       # Name of the checkpoint file
                        dirpath = model_saves_folder_path))
    
    return save_callbacks
        
