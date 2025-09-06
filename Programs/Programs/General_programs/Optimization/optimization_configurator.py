from .optimizers_configurator import Optimizers_configurator
from .schedulers_configurator import Schedulers_configurator

class Optimization_configurator():
    def __init__(self, optimization_config):
        self.optimizers_configurator = Optimizers_configurator(optimization_config['optimizers_config'])
        self.schedulers_configurator = Schedulers_configurator(optimization_config['schedulers_config'])


    def configure_optimizers(self, model):
        return self.optimizers_configurator.configure_optimizers(model)

    def configure_schedulers(self, optimizers):
        return self.schedulers_configurator.configure_schedulers(optimizers)

    def configure_optimization(self, model):
        optimizers = self.configure_optimizers(model)
        schedulers = self.configure_schedulers(optimizers)

        return optimizers, schedulers
        


    

    
    




