import torch
import numpy as np

class Place_to_transition_incidence_matrix():
    """
    Auxiliary object to build the State_graph.
    Manages the tensorisation of the "place_to_transition_incidence_matrix" part of
    the "State_graph".
    """

    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, places, transitions, pre):
        """
        Returns a "Number of transitions x Number of places" torch.tensor
        corresponding to the place_to_transition_incidence_matrix of the "State_graph" 

        - places must be a list of "Place" objects.
        - transitions must be a list of "Transition" objects.
        - pre must be a "Pre" object

        """

        # Initialize the place_to_transition_incidence_matrix to a 0-valued matrix with the right size
        B_p_to_t = np.zeros((len(transitions), len(places)))

        # Build place_to_transition_incidence_matrix by iterating
        # over each place and each transition and by using the relation
        # described in the report 
        for place_index, place in enumerate(places):
            for transition_index, transition in enumerate(transitions):
                B_p_to_t[transition_index, place_index] =  pre(place, transition)
        
        return torch.tensor(B_p_to_t, dtype = torch.float32, device = self.device)
