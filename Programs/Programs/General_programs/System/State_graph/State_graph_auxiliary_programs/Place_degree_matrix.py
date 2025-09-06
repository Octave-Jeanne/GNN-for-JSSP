import torch
import numpy as np

class Place_degree_matrix():
    """
    Auxiliary object to build the State_graph.
    Manages the tensorisation of the "place_degree_matrix" part of
    the "State_graph".
    """
    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, B_t_to_p):
        """
        Returns a "Number of places x Number of places" torch.tensor
        corresponding to the "place_degree_matrix" of the "State_graph" 

        - B_t_to_p must be a "Number of places x Number of transitions" torch tensor
        coresponding to the "transition_to_places_incidence_matrix" of the "State_graph"
        """

        # Initialize the place_degree_matrix to a 0-valued matrix with the right size
        D_p = np.zeros((len(B_t_to_p), len(B_t_to_p)))

        # Build place_degree_matrix by iterating over each place
        # and summing the weights of the edges pointing toward them
        for place_index in range(len(B_t_to_p)):
            D_p[place_index, place_index] = B_t_to_p[place_index, :].sum().clone().detach().item()
        
        return torch.tensor(D_p, dtype = torch.float32, device = self.device)
