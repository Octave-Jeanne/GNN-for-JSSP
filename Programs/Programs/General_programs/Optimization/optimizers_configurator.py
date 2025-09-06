import torch

class Optimizers_configurator():
    def __init__(self, optimizers_config):
        self.optimizers_config = optimizers_config

    def configure_optimizers(self, model):
        # Normally only one optimizer should be used but in the specific cases of GANs
        # there can be multiple optimizers, hence the list

        optimizers = []
        for optimizer_name in self.optimizers_config.keys():

            # Get the type of optimizer to use
            optimizer_type = self.optimizers_config[optimizer_name]['type']

            # Get the user's specifications
            optimizer_config = self.optimizers_config[optimizer_name]['config']

            # Specific optimizer config (the method are the same besides the optimizer object that is called)
            # New "configure_..." method should be added whenever a new class of optimizer is used

            if optimizer_type == 'Adam':
                optimizers.append(self.configure_Adam(model, optimizer_config))

            elif optimizer_type == 'AdamW':
                optimizers.append(self.configure_AdamW(model, optimizer_config))
            
            elif optimizer_type == 'SGD':
                optimizers.append(self.configure_SGD(model, optimizer_config))

        return optimizers
                
    # Change the default config to incorporate the user's specifications
    def get_optimizer_config(self, default_config, user_config):
        default_config.update(user_config)
        return default_config


    # Specific optimizer config (the method are the same besides the optimizer object that is called)
    # New "configure_..." method should be added whenever a new class of optimizer is used

    def configure_Adam(self, model, user_config):
        dummy_param = [torch.nn.Parameter(torch.empty(1))]
        default_optimizer = torch.optim.Adam(dummy_param)
        default_config = default_optimizer.defaults
        optimizer_config = self.get_optimizer_config(default_config, user_config)
        return torch.optim.Adam(params = model.parameters(), **optimizer_config)

    def configure_AdamW(self, model, user_config):
        dummy_param = [torch.nn.Parameter(torch.empty(1))]
        default_optimizer = torch.optim.AdamW(dummy_param)
        default_config = default_optimizer.defaults
        optimizer_config = self.get_optimizer_config(default_config, user_config)
        return torch.optim.AdamW(params = model.parameters(), **optimizer_config)

    def configure_SGD(self, model, user_config):
        dummy_param = [torch.nn.Parameter(torch.empty(1))]
        default_optimizer = torch.optim.SGD(dummy_param)
        default_config = default_optimizer.defaults
        optimizer_config = self.get_optimizer_config(default_config, user_config)
        return torch.optim.SGD(params = model.parameters(), **optimizer_config)