import torch 
#from ...Upstream.upstream import Upstream
from ....Upstream.upstream import Upstream
from .Urgency_auxiliary_programs.machine_waiting_places_urgency import machine_waiting_type_places_urgency
from .Urgency_auxiliary_programs.other_places_urgency import other_places_urgency

class Urgency():
    """
    Auxiliary object to update the "State_graph".
    Build the "urgency" place attribute of the "State_graph"
    accordingly to what is written in the report
    """
    def __init__(self):
        """
        - Select the hardware over which the output of the
        __call__ method will be assigned.

        - Initialize the "Upstream" auxiliary objects which manages the operation of 
        getting the upstream nodes of one specific node that verify some constraint
        """

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.upstream = Upstream()

    def __call__(self,
                marking,
                temporisation,
                place_to_transition_incidence_matrix,
                transition_to_place_incidence_matrix,
                place_is_active_batch_sended_type,
                place_is_machine_waiting_type):
        
        """
        Returns a "Number of places x 1" sized torch.tensor corresponding to the urgency
        attribute of each place based on the criteria described in the report

        Requirements :
        - marking must be a "Number of places x 1" sized torch.tensor containing
        the marking of each place
        - temporisation must be a "Number of places x 1" sized torch.tensor containing
        the temporisation of each place
        - place_to_transition_incidence_matrix must be a "Number of transitions x Number of places" sized torch.tensor 
        corresponding to the place_to_transition_incidence_matrix of the "State_graph" 
        - transition_to_place_incidence_matrix must be a "Number of places x Number of transitions" sized torch.tensor 
        corresponding to the transition_to_place_incidence_matrix of the "State_graph" 
        - place_is_active_batch_sended_type must be a "Number of places x 1" boolean sized torch.tensor containing
        the "is 'batch_sended' type" info of each place
        - place_is_machine_waiting_type must be a "Number of places x 1" boolean sized torch.tensor containing
        the "is 'machine_waiting' type" info of each place

        """

        # Initialize the urgency to a 0-valued vector
        urgency = torch.zeros(marking.size())

        # Update the urgency vector with respect to the "machine_waiting" type places
        # (See "machine_waiting_type_places_urgency" for more info)
        urgency, filtered_place_to_transition_incidence_matrix, filtered_transition_to_place_incidence_matrix = machine_waiting_type_places_urgency(place_to_transition_incidence_matrix,
                                                                                                                                                                transition_to_place_incidence_matrix,
                                                                                                                                                                place_is_machine_waiting_type,
                                                                                                                                                                urgency)

        # Update the urgency vector with respect to the other places
        # (See "other_places_urgency" for more info)
        urgency = other_places_urgency( self.upstream,
                                        place_is_active_batch_sended_type,
                                        temporisation,
                                        filtered_place_to_transition_incidence_matrix,
                                        filtered_transition_to_place_incidence_matrix,
                                        urgency)        

        return urgency.to(self.device)
    
    
    
