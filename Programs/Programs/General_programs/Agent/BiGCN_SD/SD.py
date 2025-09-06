from torch import nn

class Soft_decision(nn.Module):
    """
    Auxiliary object used to generate the agent's policy
    """

    def __init__(self,
                waiting_time_soft_decision,
                firing_soft_decision,
                BiGCN_processor
                ):
        """
        - initialize the nn.Module wise part

        - Stores the auxiliary objects used in the forward method

        Requirements :
        - "waiting_time_soft_decision" must be a "Waiting_time_soft_decision" object.
        - "firing_soft_decision" must be a "Firing_soft_decision" object.
        - "BiGCN_processor" must be a "BiGCN_processor" object.
        """

        super().__init__()

        self.waiting_time_soft_decision = waiting_time_soft_decision
        self.firing_soft_decision = firing_soft_decision
        self.BiGCN_processor = BiGCN_processor

    def forward(self, state_graph):
        """
        Returns a soft firing sequence and a waiting time based on the state_graph processing by a BiGCN.

        Requirements :
        - "state_graph" must be a State_graph object.
        """

        # Process the state_graph using a BiGCN
        current_transition_feature_matrix, current_place_feature_matrix = self.BiGCN_processor(state_graph)

        # Use the processed state_graph to generate a soft firing sequence
        soft_firing_sequence = self.firing_soft_decision(current_transition_feature_matrix)

        # Use the processed state_graph to generate a waiting time
        waiting_time = self.waiting_time_soft_decision(current_place_feature_matrix, current_transition_feature_matrix)
        
        return soft_firing_sequence, waiting_time