import torch
from torch import nn
from .SD_aux.Get_waiting_time import Get_minimal_waiting_time

class Soft_decision(nn.Module):
    """
    Auxiliary object used to generate the firing decision of the agent
    """
    def __init__(self):
        """
        - initialize the nn.Module wise part

        - Select the hardware over which the output of the
        __call__ method will be assigned.

        - Initialize the auxiliary "Get_minimal_waiting_time" for the forward :
        """

        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.get_minimal_waiting_time = Get_minimal_waiting_time()

    def forward(self, state_graph):
        """
        Returns the policy to fire every possible transition and wait the minimal amont of time

        Requirements :
            - "state_graph" must be a "State_graph" object
        """

        soft_decision = torch.ones(len(state_graph.transition_feature_matrix), device = self.device)
        waiting_time = self.get_minimal_waiting_time(state_graph)
        return soft_decision.unsqueeze(1), waiting_time
