from torch import nn
import torch
from tqdm import tqdm
import os

from .Reward.step_reward import step_reward
from .Reward.end_reward import end_reward

from ..Agent.Dummy_SD.SD import Soft_decision
from ..Agent.Hard_decision.HD import Hard_decision
from ..Agent.agent import Agent


import dill


class RL_loss(nn.Module):
    """
    Object used to run a simulation and generate some metrics based on how well the agent behaves.
    """
    def __init__(self, temporary_saves_folder, step_limit, kl_weight, waiting_time_divergence_weight):
        """
        - Initialise the nn.Module wise part

        - Select the hardware over which the output of the
        __call__ method will be assigned.

        - store the necessary parameters "entropy_weight" and "step_limit".
        """
        super().__init__()
        self.save_path = os.path.join(temporary_saves_folder, 'old_agent.pth')
        self.step_limit = step_limit
        self.dummy_agent = Agent(soft_decision = Soft_decision(),
                                 hard_decision = Hard_decision())
        
        self.mse = nn.MSELoss()
        self.kl_weight = kl_weight
        self.waiting_time_divergence_weight = waiting_time_divergence_weight
        
    
    def update_old_agent(self, agent):
        torch.save(agent, self.save_path, pickle_module = dill)


    def forward(self, agent, system, data_index, batch_size, mode, epoch):
        """
        Returns metrics based on how well the agent behaved while running a simulation.

        Requirements :
        - "agent" must be an "Agent" object.
        - "simulation" must be a "Simulation" object.
        """

        old_agent = torch.load(self.save_path)

        # Initialize the metrics to 0
        reward = 0
        policy_log = 0
        old_policy_log = 0
        waiting_time_mse = 0

        # Initialize a step count to prevent infinit loops
        step = 0
        
        # Initialize a progress bar to provide some feedback on how the computations are progressing
        progress_bar = tqdm(total=self.step_limit, desc = f'{mode} - epoch {epoch} : Simulation {data_index}/{batch_size} processing state (worse case scenario)')

        # The simulation should run until it the end
        while (not system.in_final_state()) and step <self.step_limit:
            step += 1
            progress_bar.update(1)



            # Run one simulation step in train mode so that the reward is computed
            soft_firing_sequence, waiting_time, hard_firing_sequence = agent(system.state_graph)
            policy_log += torch.log((hard_firing_sequence*soft_firing_sequence + (1-hard_firing_sequence)*(1-soft_firing_sequence))).sum()

            old_soft_firing_sequence, old_waiting_time, old_hard_firing_sequence = old_agent(system.state_graph)
            old_policy_log += torch.log((old_hard_firing_sequence*old_soft_firing_sequence + (1-old_hard_firing_sequence)*(1-old_soft_firing_sequence))).sum()

            system.update(hard_firing_sequence, waiting_time)

            

            # Update loss terms
            reward += step_reward(system.state_graph)
            waiting_time_mse += self.mse(waiting_time, old_waiting_time)

        if step>= self.step_limit:
            print(f'Agent could not finish the simulation under the specified step limit of {self.step_limit} steps.\nThe agent will be replaced by a dummy agent for the rest of this simulation.\nThe log policy will be locked to the current value until this simulation is finished')
            while (not system.in_final_state()):
                progress_bar.update(1)

                # Run one simulation step in train mode so that the reward is computed
                soft_firing_sequence, waiting_time, hard_firing_sequence = self.dummy_agent(system.state_graph)
                system.update(hard_firing_sequence, waiting_time)

                # Update loss terms
                reward += step_reward(system.state_graph)
       
        
        if policy_log == -torch.inf:
            print('The log policy is infinit hence the current simulation will be ignored.')
            return {'loss' : 0, 
                    'reward' : 0, 
                    'policy_log' : 0,
                    'kl': 0,
                    'waiting_time_mse': 0,
                    'infinit_policy_log': True}

        # Update loss terms
        reward += end_reward(system.state_graph)
        policy_log_squared = policy_log**2
        
        # Compute the policy gradient loss
        loss = ((reward-self.kl_weight*(1-old_policy_log))*policy_log - self.kl_weight*policy_log_squared/2) + self.waiting_time_divergence_weight*waiting_time_mse

        kl = policy_log - old_policy_log

        return {'loss' : loss, 
                'reward' : reward, 
                'policy_log' : policy_log,
                'kl': kl,
                'waiting_time_mse': waiting_time_mse,
                'infinit_policy_log': False}
    




