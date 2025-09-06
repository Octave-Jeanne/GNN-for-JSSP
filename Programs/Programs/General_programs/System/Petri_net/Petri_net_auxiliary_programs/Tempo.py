import torch

class Tempo():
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

    def __call__(self, places):
        """
        Returns a torch.tensor object containing the temporisation
        value of each place in the input <"places"> while conserving
        the order.

        - Places must be a list of "Place" objects.

        """
        
        temporisation = []
        for place in places:
            temporisation.append(
                        place.temporisation
                        )

        return torch.tensor(temporisation, dtype = torch.float32, device = self.device)

