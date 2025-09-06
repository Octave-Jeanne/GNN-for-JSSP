import torch

class Schedulers_configurator:
    def __init__(self, schedulers_config):
        self.schedulers_config = schedulers_config

    def configure_schedulers(self, optimizers):
        schedulers = []

        for optimizer_index, scheduler_name in enumerate(self.schedulers_config.keys()):
            # Get the type of scheduler and corresponding config
            scheduler_type = self.schedulers_config[scheduler_name]['type']
            scheduler_config = self.schedulers_config[scheduler_name]['config']

            # Get the optimizer that this scheduler is associated with
            optimizer = optimizers[optimizer_index]

            # Add methods for each type of scheduler
            if scheduler_type == 'StepLR':
                schedulers.append(self.configure_StepLR(optimizer, scheduler_config))
            elif scheduler_type == 'ReduceLROnPlateau':
                schedulers.append(self.configure_ReduceLROnPlateau(optimizer, scheduler_config))

        return schedulers

    # Method to update default config with user specifications
    def get_scheduler_config(self, default_config, user_config):
        default_config.update(user_config)
        return default_config

    # Specific scheduler config methods
    def configure_StepLR(self, optimizer, user_config):
        default_config = {'step_size': 10, 'gamma': 0.1}  # Some important default params
        scheduler_config = self.get_scheduler_config(default_config, user_config)
        return torch.optim.lr_scheduler.StepLR(optimizer, **scheduler_config)

    def configure_ReduceLROnPlateau(self, optimizer, user_config):
        default_config = {'mode': 'min', 'factor': 0.1, 'patience': 10}  # Default params
        scheduler_config = self.get_scheduler_config(default_config, user_config)
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_config)
