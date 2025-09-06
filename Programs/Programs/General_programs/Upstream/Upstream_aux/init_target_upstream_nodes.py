import torch
import numpy as np

class Init_target_upstream_nodes():
    """
    Auxiliary object meant to be used in "Upstream.__call__"
    """
     
    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self,
                target_node_type,
                place_to_transition_incidence_matrix,
                transition_to_place_incidence_matrix,
                ):
        """
        Returns a 0-valued torch.tensor with size :
            - "Number of places x 1" if "target_node_type" is "place"
            - "Number of transitions x 1" if "target_node_type" is "transition"
        
        Requirements :
        - "target_node_type" must be a string with value comprised in the values below :
            -"place"
            -"transition"
        
        - "place_to_transition_incidence_matrix" must be a "Number of transtions x Number of places" sized tensor
        corresponding to the "place_to_transition_incidence_matrix" of the considered "State_graph"

        - "transition_to_place_incidence_matrix" must be a "Number of places x Number of transitions" sized tensor
        corresponding to the "transition_to_place_incidence_matrix" of the considered "State_graph"
        """
        
        # If the target node type is "place" then the size should be "Number of places x 1"
        if target_node_type == "place":
            target_upstream_nodes = np.zeros(len(transition_to_place_incidence_matrix))

        # If the target node type is "transition" then the size should be "Number of transitions x 1"
        else:
            target_upstream_nodes = np.zeros(len(place_to_transition_incidence_matrix))
        
        return torch.tensor(target_upstream_nodes, dtype = torch.float32, device = self.device)


