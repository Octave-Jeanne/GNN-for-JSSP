from torch import nn
import torch
from ....Upstream.upstream import Upstream


class Impose_cost_and_multiple_attribution_constraint(nn.Module):
    """
    Object used to enforce the multiple token attribution and token cost constraints
    on the soft decision.
    """

    def __init__(self):
        """
        - initialize the nn.Module wise part

        - Select the hardware over which the output of the
        __call__ method will be assigned.

        - Initialize the auxiliary object "upstream" to manage the operations of finding the upstream places or transitions within a path of chosen length.
        """

        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.upstream = Upstream()

    def forward(self, state_graph, firing_sequence):
        """
        Returns a firig sequence over which the multiple token attribution and token cost constraints
        are enforced.

        Requirements :
        - "state_graph" must be a "State_graph" object.
        - "firing_sequence" must be a "Number of transitions x 1" sized torch.tensor
        corresponding on the firing sequence over which the constraints should be imposed.
        """

        # Get the state_graph attributes that are necessary to compute the place leave delay
        # Clone them to prevent unintentionnal modifications on them
        place_to_transition_incidence_matrix = state_graph.place_to_transition_incidence_matrix.clone()
        transition_to_place_incidence_matrix = state_graph.transition_to_place_incidence_matrix.clone()
        place_feature_matrix = state_graph.place_feature_matrix.clone()
        
        # Enforce the constraints on each firing sequence component by iterating over "firing_sequence"
        for transition_index, is_fired in enumerate(firing_sequence):
            if is_fired:
                # Get the "is <place> upstream to the considered transition" info in the form of a "Number of places x 1" sized boolean torch.tensor
                upstream_places = self.upstream(
                                                current_node_type = "transition",
                                                target_node_type = "place",
                                                length = 1,
                                                place_to_transition_incidence_matrix = place_to_transition_incidence_matrix,
                                                transition_to_place_incidence_matrix = transition_to_place_incidence_matrix,
                                                node_index = transition_index
                                                )
                
                # If the marking is unsufficient kill the firing order
                # This condition enforces the cost constraint
                if torch.min(place_feature_matrix[upstream_places, 0]).int() == 0:
                    firing_sequence[transition_index] = 0
                
                # Else update the marking to take the fact that some token are already used for some other firing into account
                # This condition enforces the multiple token attribution constraint
                else:
                    place_feature_matrix[upstream_places, 0] = place_feature_matrix[upstream_places, 0] - 1
                    pass

        
        return firing_sequence