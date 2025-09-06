from ....Upstream.upstream import Upstream
import torch

class Get_fireable_transitions_based_on_cost_only():
    """
    Object used to enforce the multiple token attribution and token cost constraints
    on the soft decision.
    """
    def __init__(self):
        """
        - Select the hardware over which the output of the
        __call__ method will be assigned.

        - Initialize the auxiliary object "upstream" to manage the operations of finding the upstream places or transitions within a path of chosen length.
        """

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.upstream = Upstream()

    def __call__(self, state_graph):
        """
        Returns the "is <transition> has the necessary token ressources to be fired" in the 
        form of a "Number of transitions x 1" sized torch.tensor
        """

        # Get the state_graph attributes that are necessary
        # Clone them to prevent unintentionnal modifications on them
        transition_feature_matrix = state_graph.transition_feature_matrix.clone()
        place_to_transition_incidence_matrix = state_graph.place_to_transition_incidence_matrix.clone()
        transition_to_place_incidence_matrix = state_graph.transition_to_place_incidence_matrix.clone()
        place_feature_matrix = state_graph.place_feature_matrix.clone()

        # Initialize all "is <transition> fireable" info to True
        is_fireable = torch.ones(len(transition_feature_matrix), device = self.device)

        # Check if each transition is fireable based on cost only by iterating over is_fireable
        for transition_index, _ in enumerate(is_fireable):
            # Get the "is <place> upstream to the considered transition" info in the form of a "Number of places x 1" sized boolean torch.tensor
            upstream_places = self.upstream(
                                            current_node_type = "transition",
                                            target_node_type = "place",
                                            length = 1,
                                            place_to_transition_incidence_matrix = place_to_transition_incidence_matrix,
                                            transition_to_place_incidence_matrix = transition_to_place_incidence_matrix,
                                            node_index = transition_index
                                            )
            
            # If there is one upstream place where there is no token then the transition is not
            # fireable
            if torch.min(place_feature_matrix[upstream_places, 0]) == 0:
                    is_fireable[transition_index] = 0
                    
        return is_fireable
                