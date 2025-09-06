import torch
import numpy as np

class Transition_degree_matrix():
    """
    Auxiliary object to build the State_graph.
    Manages the tensorisation of the "transition_degree_matrix" part of
    the "State_graph".
    """
     
    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, B_p_to_t):
        """
        Returns a "Number of transitions x Number of transitions" torch.tensor
        corresponding to the "transition_degree_matrix" of the "State_graph" 

        - B_p_to_t must be a "Number of transitions x Number of places" torch tensor
        coresponding to the "place_to_transition_incidence_matrix" of the "State_graph"
        """

        # Initialize the transition_degree_matrix to a 0-valued matrix with the right size
        D_t = np.zeros((len(B_p_to_t), len(B_p_to_t)))

        # Build place_degree_matrix by iterating over each place
        # and summing the weights of the edges pointing toward them
        for transition_index in range(len(B_p_to_t)):
            D_t[transition_index, transition_index] = B_p_to_t[transition_index, :].sum().clone().detach().item()
        
        return torch.tensor(D_t, dtype = torch.float32, device = self.device)
