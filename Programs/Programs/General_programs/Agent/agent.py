from torch import nn
import os

class Agent(nn.Module):
    """
    Object use to generate the policy that will be used to update the simulation
    """

    def __init__(self, soft_decision, hard_decision):
        """
        - initialize the n.Module-wise part

        - store the auxiliary objects in the argument as attributes

        Requirements :
        - "soft_decision" must be an "Soft_decision" object.
        - "hard_decision" must be an "Hard_decision" object.
        """

        super().__init__()
        self.soft_decision = soft_decision
        self.hard_decision = hard_decision

    def assign_save_path(self, save_folder_path, save_name):
        """
        Set the path where to save the agent's parametric configuration as an attribute.

        Requirements :
        - "save_folder_path" must be a string corresponding to a valid directory.
        - "save_name" must be a string corresponding to the name of the file where the parametric configuration while be saved.
        """
        # Create the directory given as "save_folder_path" if necessary.
        os.makedirs(save_folder_path, exist_ok=True)

        self.save_path = os.path.join(save_folder_path, f'{save_name}.pth')

        
        
    
    def forward(self, state_graph):
        """
        Returns a policy to update the simulation based on the state_graph.

        Requirements :
        - "state_graph" must be a "State_graph" object.
        """

        # Generate the soft policy using the soft_decision module.
        soft_firing_sequence, waiting_time = self.soft_decision(state_graph)

        # Constrains the soft policy using the hard_decision module.
        hard_firing_sequence = self.hard_decision(state_graph, soft_firing_sequence)

        return soft_firing_sequence, waiting_time, hard_firing_sequence
    
    
        
    