from torch.optim import SGD, AdamW

def optimizer_setup(optimizer_config, simulation_runner):
    """
    Returns a torch.optim optimizer based on "optimizer_config" and where the parameters to
    optimize are those of "simulation_runner".
    """
    optimizer_name = list(optimizer_config.keys())[0]

    if optimizer_name == "SGD":
        optimizer = SGD(lr = optimizer_config[optimizer_name]['lr'],
                        momentum = optimizer_config[optimizer_name]['momentum'],
                        params = simulation_runner.agent.parameters(),
                        maximize = optimizer_config.get('maximize', False))
        
    
    if optimizer_name == 'AdamW':
        return AdamW(lr = optimizer_config[optimizer_name]['lr'],
                     betas = optimizer_config[optimizer_name]['betas'],
                     eps = optimizer_config[optimizer_name]['eps'],
                     weight_decay = optimizer_config[optimizer_name]['weight_decay'],
                     params = simulation_runner.agent.parameters(),
                     maximize = optimizer_config.get('maximize', False))
    
    #######################################################
    # Put other optimizer builds here
    ######################################################

    return optimizer