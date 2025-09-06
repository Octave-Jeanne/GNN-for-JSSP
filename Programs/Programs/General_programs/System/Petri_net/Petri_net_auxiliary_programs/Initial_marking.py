import torch

class Initial_marking():
    """
    Auxiliary object to build the Petri Net.
    Manages the initial marking properties of the net.
    """

    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, places):
        """
        Returns a torch.tensor object containing the initial marking
        value of each place in the input <"places"> while conserving
        the order.

        - Places must be a list of "Place" objects.

        """
        
        marking = []
        for place in places:
            marking.append(
                        place.token
                        )

        return torch.tensor(marking, dtype = torch.float32, device = self.device)
