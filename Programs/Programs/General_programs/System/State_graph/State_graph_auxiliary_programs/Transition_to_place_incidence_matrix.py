import torch
import numpy as np

class Transition_to_place_incidence_matrix():
    """
    Auxiliary object to build the State_graph.
    Manages the tensorisation of the "transition_to_place_incidence_matrix" part of
    the "State_graph".
    """

    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, places, transitions, post):
        """
        Returns a "Number of places x Number of transitions" torch.tensor
        corresponding to the transition_to_places_incidence_matrix of the "State_graph" 

        - places must be a list of "Place" objects.
        - transitions must be a list of "Transition" objects.
        - post must be a "Post" object

        """

        # Initialize the transition_to_places_incidence_matrix to a 0-valued matrix with the right size
        B_t_to_p = np.zeros((len(places), len(transitions)))

        # Build transition_to_places_incidence_matrix by iterating
        # over each place and each transition and by using the relation
        # described in the report 
        for place_index, place in enumerate(places):
            for transition_index, transition in enumerate(transitions):
                B_t_to_p[place_index, transition_index] =  post(place, transition)
        
        return torch.tensor(B_t_to_p, dtype = torch.float32, device = self.device)
