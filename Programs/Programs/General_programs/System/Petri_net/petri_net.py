import torch

from .Petri_net_auxiliary_programs.Tempo import Tempo
from .Petri_net_auxiliary_programs.Initial_marking import Initial_marking
from .Petri_net_auxiliary_programs.Patience import Patience
from .Petri_net_auxiliary_programs.Incidence_matrix import Incidence_matrix 



class Petri_net():
    """
    Petri Net used to update the system (see the report for more info)
    """

    def __init__(self,
                places,
                transitions,
                pre,
                post):
        
        """
        Initialize the Petri Net using its auxiliary objects. 
        For more info see 
        - Auxiliary_objects.Tempo 
        - Auxiliary_objects.Initial_marking
        - Auxiliary_objects.Patience
        - Auxiliary_objects.Incidence_matrix

        Requirements:
        - places must be a list of "Place" objects.
        - transitions must be a list of "Transition" objects.
        - pre must be a "Pre" object.
        - post must be a "Post" object.

        """

        # Create the auxiliary objects
        tempo = Tempo()
        marking = Initial_marking()
        patience = Patience()
        get_Petri_Net_incidence_matrix = Incidence_matrix()

        # Get a 1D torch tensor containing the temporisation value of the places of the Petri Net
        # Turn it into a "Number of places x 1" sized tensor using torch's unsqueeze method for convenience when manipulating this vector through the "State_graph" object
        self.initial_temporisation = tempo(places).unsqueeze(1)

        # Get a 1D torch tensor containing the temporisation value of the places of the Petri Net
        # Turn it into a "Number of places x 1" sized tensor using torch's unsqueeze method for convenience when manipulating this vector through the "State_graph" object
        # and for compatibility with matricial product used in the "update" method
        self.initial_marking = marking(places).unsqueeze(1)

        # Get a 1D torch tensor containing the  patience value of the places of the Petri Net
        # Turn it into a "Number of places x 1" sized tensor using torch's unsqueeze method for convenience when manipulating this vector through the "State_graph" object
        self.initial_patience = patience(places).unsqueeze(1)

        # Get a 2D tensor with size "Number of places x Number of transitions" corresponding to the incidence matrix of the Petri Net
        self.incidence_matrix = get_Petri_Net_incidence_matrix(places, transitions, pre, post)
        
        # Initial simulation time set to 0
        self.current_time = 0



    def setup(self):
        """
        Re-initialize the variable attributes of Petri Net.
        This method is meant to be called at the beginning of each simulation. 
        """

        self.marking = self.initial_marking
        self.temporisation = self.initial_temporisation
        self.patience = self.initial_patience
        self.current_time = 0


    
    def update(self, firing_sequence, waiting_time, is_active_batch_sended_type):
        """
        Update the attribute of the Petri Net using the relation defined in the report
        """

        # Compute the new marking using the relation defined in the report
        new_marking = torch.matmul(self.incidence_matrix, firing_sequence.float()) + self.marking

        # Update the temporisation of the "is_active_batch_sended_type" nodes to account for the changes of the delay until the delivery deadline
        # induced by the time update
        self.temporisation[is_active_batch_sended_type] = self.temporisation[is_active_batch_sended_type] - waiting_time

        # Update the patience using the relation defined in the report
        token_presence = (new_marking>=1).int()
        token_transfered = (new_marking == self.marking).int()
        self.patience = token_presence*(token_transfered*self.patience + waiting_time)

        # Update the marking attribute of the Petri Net 
        self.marking = new_marking

        # Update the current_time value
        self.current_time += waiting_time


   