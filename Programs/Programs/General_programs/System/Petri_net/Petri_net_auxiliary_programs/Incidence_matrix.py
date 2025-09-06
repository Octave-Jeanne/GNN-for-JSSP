import torch
import numpy as np

class Incidence_matrix():
    """
    Auxiliary object to build the Petri Net.
    Manages the temporisation properties of the net.
    """

    def __init__(self):
        """
        Select the hardware over which the output of its
        __call__ method will be assigned.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, places, transitions, pre, post):
        """
        Returns a torch.tensor object corresponding to the incidence matrix <"W">
        of the Petri Net. 

        - Places must be a list of "Place" objects.
        - Transitions must be a list of "Transition" objects.
        - Pre must be a "Pre" object
        - Post must be a "Post" object

        """

        # Initialize the incidence matrix to the null matrix
        W = np.zeros((len(places), len(transitions)))

        """
        Construct W iteratively using the definition below :

        W_ij = post(place_i, transition_j) - pre(place_i, transition_j)

        """

        for place_index, place in enumerate(places):
            for transition_index, transition in enumerate(transitions):
                W[place_index, transition_index] = post(place, transition) - pre(place, transition)
        
        return torch.tensor(W, dtype = torch.float32, device = self.device)
