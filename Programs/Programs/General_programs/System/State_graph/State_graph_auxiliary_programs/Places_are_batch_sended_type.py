import torch
import numpy as np

class Places_are_batch_sended_type():
    """
    Auxiliary object to build the State_graph.
    Manages the tensorisation of the "place_is_batch_sended_type" info.
    """

    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def __call__(self, places):
        """
        Returns a "Number of places x 1" torch.tensor containing the information
         "<place> 's type is 'batch_sended' " in the form of a boolean

        - Places must be a list of "Place" objects.

        """

        # Initialize the output as a 0-valued array
        place_is_batch_sended_type = np.zeros(len(places))

        # Get the "is 'batch_sended' " info by iterating over the places list
        for place_index, place in enumerate(places):
            if place.place_type == "batch_sended":
                place_is_batch_sended_type[place_index] = True

        
        return torch.tensor(place_is_batch_sended_type, dtype = torch.bool, device = self.device)
                