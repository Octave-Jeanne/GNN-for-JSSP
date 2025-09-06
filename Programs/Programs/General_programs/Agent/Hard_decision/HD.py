from torch import nn

from .HD_aux.Cost import Impose_cost_and_multiple_attribution_constraint
from .HD_aux.Time import Impose_time_constraint

class Hard_decision(nn.Module):
    """
    Auxiliary object used to generate the firing decision of the agent
    """
    def __init__(self):
        """
        - initialize the nn.Module wise part

        - Select the hardware over which the output of the
        __call__ method will be assigned.

        - Initialize the auxiliary objects necessary for the forward :
            - "Impose_cost_and_multiple_attribution_constraint" is used to enforce the token cost and the "no multiple attribution using the same token" constraints.
            - "Impose_time_constraint" is used to enforce the time constraint.
        """

        super().__init__()
        self.impose_cost_and_single_attribution_constraint = Impose_cost_and_multiple_attribution_constraint()
        self.impose_time_constraint = Impose_time_constraint()

    def forward(self, state_graph, soft_firing_sequence, threshold = 0.5):
        """
        Returns an admissible firing sequence based on "soft_firing_sequence".

        Requirements :
        - "state_graph" must be a "State_graph" object.
        - "soft_firing_sequence" must be a "Number of transitions x 1" sized torch.tensor
        """

        # Generate an unconstrained firing sequence by thresholding "soft_firing_sequence"
        hard_firing_sequence = (soft_firing_sequence.clone().detach()>threshold).int()

        # Enforce the constraints on the firing sequence
        hard_firing_sequence = self.impose_cost_and_single_attribution_constraint(state_graph, hard_firing_sequence)
        hard_firing_sequence = self.impose_time_constraint(state_graph, hard_firing_sequence)
        
        return hard_firing_sequence
    
        










