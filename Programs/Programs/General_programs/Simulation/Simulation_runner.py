import lightning as L
import torch
from pytorch_lightning.loggers import WandbLogger
from torch.optim import SGD
import wandb
from tqdm import tqdm

from ..Agent.agent import Agent
from ..Agent.BiGCN_SD.Build.build_BiGCN_soft_decision import build_soft_decision
from ..Agent.Hard_decision.HD import Hard_decision
from ..Loss.RL_loss import RL_loss


default_config = {'BiGCN': {
                            'out_initial_place_feature_number': 50,
                            'out_initial_transition_feature_number': 50,
                            'message_passing_place_feature_number': 50,
                            'message_passing_transition_feature_number': 50,
                            'activation': 'SiLU',
                            'depth': 6,
                            'use_bias': False
                            },

                    'waiting_time_soft_decision':
                            {
                            'activation': 'ReLU',
                            'use_bias': True
                            },
                    'firing_soft_decision':
                            {
                             'use_bias': False
                             }
                }








class Simulation_runner(L.LightningModule):
    """
    Object used to run simulations in two mode :
    - "Train" where the agent associated to the runner is optimized through policy-gradient descent based reinforcement learning.
    - "Inference" to run the simulation faster than in "Train" mode by bypassing the optimization related computations.

    This object is constrained to be compatible with PyTorch Lightning's framework. For more info see :
    https://lightning.ai/docs/pytorch/stable/common/lightning_module.html
    """


    def __init__(self, agent = Agent(soft_decision = build_soft_decision(default_config), hard_decision = Hard_decision()), step_limit = 100):
        """
        - initialize the L.LightningModule-wise part

        - store the argument to use them in other methods

        Requirements :
        - "agent" must be an "Agent" object.
        - "loss"  must be a "RL_loss" object.
        - "optimizer" must be an optimizer from the "torch.Optim" module
        """

        super().__init__()
        self.agent = agent
        self.step_limit = step_limit
        

####################################################################################################################################################################
####################################################################################################################################################################
####################################################################################################################################################################

# Train mode related methods # Train mode related methods # Train mode related methods # Train mode related methods # Train mode related methods

####################################################################################################################################################################
####################################################################################################################################################################
####################################################################################################################################################################



    def prepare_for_train(self, loss, optimization_configurator):
        self.loss = loss
        self.optimization_configurator = optimization_configurator
        if type(self.loss) == RL_loss:
            self.loss.update_old_agent(self.agent)
        
    
    
    def configure_optimizers(self):
        """
        Mandatory L.LightningModule method that needs to be overriden to use PyTorch Lightning's framework 
        """
        return self.optimization_configurator.configure_optimization(model = self.agent)

    def on_fit_start(self):
        """
        L.LightningModule method that is called once at the beginning of each training.

        The method is overriden to initialize the monitoring of the model's gradients and parameters

        Requirements :
        - The logger assigned to the L.LightningModule by the Lightning's trainer object must be a 
        "WandBLogger" object from Lightning's framework.

        """

        self.logger.watch(self.agent, log = 'all', log_freq = 1, log_graph = False)
    

    def training_step(self, batch, batch_idx):
        """
        L.LightningModule method that is called once at each iteration over the train dataset.

        This method is used as the simulation runner's "Train" mode.

        - Run all the simulation in "batch" through the "self.loss" object.
        - logs the metrics computed through the "self.loss" object to a wandb monitoring dashboard
        - Returns the loss so that backpropagation can be done within lightning's framework. 
        """

        # Initialize the average metrics to an empty dictionnary
        average_metrics = {}
        data_count = 0

        # Evaluate the agent for each simulation in batch
        for system_index, system in enumerate(batch):

            # Make sure that the simulation is not over and re-initialize it if it is the case
            system.setup()

            # Run the simulation through "self.loss"
            system_metrics = self.loss(self.agent, system, batch_size = len(batch), data_index = system_index, mode = 'Train', epoch = self.current_epoch)

            # Update the average metrics
            self.update_average_metrics(average_metrics, system_metrics)

            if not system_metrics.get('infinit_policy_log', False):
                data_count += 1

        # Normalize the average metrics
        self.normalize_average_metrics(average_metrics, 
                                       batch_size = data_count)

        # Log the metrics
        self.log_metrics(average_metrics,
                         mode = 'Train',
                         batch_size = system_index + 1)    

        # return the loss
        return average_metrics['loss']
    
    def validation_step(self, batch, batch_idx):
        """
        L.LightningModule method that is called once at each iteration over the validation dataset.

        This method is used within the simulation runner's "Train" mode.

        - Run all the simulation in "batch" through the "self.loss" object.
        - logs the metrics computed through the "self.loss" object to a wandb monitoring dashboard
        """

        # Initialize the loss and the system count to 0
        average_metrics = {}
        data_count = 0
        # Evaluate the agent for each simulation in batch
        for system_index, system in enumerate(batch):

            # Make sure that the simulation is not over and re-initialize it if it is the case
            system.setup()

            # Run the simulation through "self.loss"
            system_metrics = self.loss(self.agent, system, batch_size = len(batch), data_index = system_index, mode = 'Validation', epoch = self.current_epoch)

            # Update the average metrics
            self.update_average_metrics(average_metrics, system_metrics)

            if not system_metrics.get('infinit_policy_log', False):
                data_count += 1

        # Normalize the average metrics
        self.normalize_average_metrics(average_metrics, 
                                       batch_size = data_count)

        # Log the metrics
        self.log_metrics(average_metrics,
                         mode = 'Validation',
                         batch_size = data_count)
        
    
    def on_after_backward(self):
        if type(self.loss) == RL_loss:
            self.loss.update_old_agent(self.agent)
            
        return super().on_after_backward()
    
         
    def on_fit_end(self):
        """
        L.LightningModule method that is called once at the end of each training.

        The method is overriden to :
        - stop the monitoring of the model's gradients and parameters
        - save the agent's parametric configuration.

        Requirements :
        - The logger assigned to the L.LightningModule by the Lightning's trainer object must be a 
        "WandBLogger" object from Lightning's framework.

        """
        wandb.unwatch(self.agent)


####################################################################################################################################################################
####################################################################################################################################################################
####################################################################################################################################################################

# Inference mode related methods # Inference mode related methods # Inference mode related methods # Inference mode related methods # Inference mode related methods

####################################################################################################################################################################
####################################################################################################################################################################
####################################################################################################################################################################


    def prepare_for_test(self, report_writer):
        self.report_writer = report_writer
        


    def test_step(self, batch, batch_idx):
        """
        L.LightningModule method that is called once at each iteration over the test dataset.

        This method is used within the simulation runner's "Inference" mode.

        Runs all the simulation in "batch", write a report on them and plot their Gant diagram.
        """

        for system in batch:
            self.report_writer.create_report(system.name, system.report_title_line)
            step = 0
            # Initialize a progress bar to provide some feedback on how the computations are progressing
            progress_bar = tqdm(total=self.step_limit, desc="Worse case progression")

            while (not system.in_final_state()) and (step < self.step_limit):
                # Update the step count and the progress bar
                step += 1
                progress_bar.update(1)

                # Use the agent to generate a policy
                _, waiting_time, hard_firing_sequence = self.agent(system.state_graph)

                # Update the report based on the agent's policy
                self.report_writer.update_report(system.name, waiting_time, hard_firing_sequence)

                # Update the system based on the agent's policy but no need to compute the reward
                system.update(firing_sequence = hard_firing_sequence,
                                waiting_time = waiting_time)
            
            self.report_writer.plot_report(system.name)
    
    
    
####################################################################################################################################################################
####################################################################################################################################################################
####################################################################################################################################################################

# metrics related methods # metrics related methods # metrics related methods # metrics related methods # metrics related methods

####################################################################################################################################################################
####################################################################################################################################################################
####################################################################################################################################################################

    def update_average_metrics(self, average_metrics, metrics):
        for metric_name in metrics.keys():
            if average_metrics.get(metric_name, 0) == 0:
                average_metrics[metric_name] = 0

            average_metrics[metric_name] += metrics[metric_name]
        
        return average_metrics
    
    def normalize_average_metrics(self, average_metrics, batch_size):
        for metric_name in average_metrics.keys(): 
            if not ('infinit_policy_log' in metric_name): 
                average_metrics[metric_name] = average_metrics[metric_name] / batch_size
        
        return average_metrics


    def log_metrics(self, metrics, mode, batch_size):
        for metric_name in metrics.keys():
            if not ('infinit_policy_log' in metric_name): 
                self.log(f'{mode} {metric_name}', metrics[metric_name], batch_size = batch_size)