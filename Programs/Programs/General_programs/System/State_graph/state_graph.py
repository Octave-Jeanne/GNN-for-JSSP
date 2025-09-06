from .State_graph_auxiliary_programs.Place_to_transition_incidence_matrix import Place_to_transition_incidence_matrix
from .State_graph_auxiliary_programs.Transition_to_place_incidence_matrix import Transition_to_place_incidence_matrix
from .State_graph_auxiliary_programs.Place_degree_matrix import Place_degree_matrix
from .State_graph_auxiliary_programs.Transition_degree_matrix import Transition_degree_matrix

from .State_graph_auxiliary_programs.Urgency import Urgency
from .State_graph_auxiliary_programs.Place_feature_matrix import Place_feature_matrix
from .State_graph_auxiliary_programs.Transition_feature_matrix import Transition_feature_matrix

from .State_graph_auxiliary_programs.Places_are_batch_sended_type import Places_are_batch_sended_type
from .State_graph_auxiliary_programs.Places_are_waiting_machine_type import Places_are_machine_waiting_type

from .State_graph_auxiliary_programs.get_active_batch_sended_type_places import get_active_batch_sended_type_places

class State_graph():
    """
    State_graph used to describe the system in a BiGCN compatible way (see the report for more info)
    """
    def __init__(self, 
                places,
                transitions,
                pre,
                post):
        """
        - Initialize all the auxiliary objects used to manage the "State_graph"

        - Builds its non-variable attributes which are:
            - Its structural attributes :
                - "transition_to_place_incidence_matrix" which is a "Number of places x Number of transitions" sized torch.tensor
                corresponding to the "State_graph" transition to place incidence matrix
                - "place_to_transition_incidence_matrix" which is a "Number of transitions x Number of places" sized torch.tensor
                corresponding to the "State_graph" place to transition incidence matrix
                corresponding to the "State_graph" transition degree matrix
                - "place_degree_matrix" which is a "Number of places x Number of places" sized diagonal torch.tensor
                corresponding to the "State_graph" place degree matrix
                - "transition_degree_matrix" which is a "Number of places x Number of places" sized diagonal torch.tensor
                corresponding to the "State_graph" transition degree matrix
            
            - Its place type attributes :
                - place_is_active_batch_sended_type is a "Number of places x 1" boolean sized torch.tensor containing
                the "is 'batch_sended' type" info of each place
                - place_is_machine_waiting_type is a "Number of places x 1" boolean sized torch.tensor containing
                the "is 'machine_waiting' type" info of each place
            
            - Its transition feature matrix which is a "Number of transitions x 2" torch.tensor containing :
                - the number of upstream nodes of each transition in the first column
                - the number of downstrem nodes of each transition in the second column

        Requirements :
        - "places" must be a list of "Place" objects.
        - "transitions" must be a list of "Transition" objects.
        - "pre" must be a "Pre" object.
        - "post" must be a "Post" object.

        """

        # Initialize the auxiliary objects related to the structure of the "State_graph"
        get_place_to_transition_incidence_matrix = Place_to_transition_incidence_matrix()
        get_transition_to_place_incidence_matrix = Transition_to_place_incidence_matrix()
        get_place_degree_matrix = Place_degree_matrix()
        get_transition_degree_matrix = Transition_degree_matrix()


        #Initialize the auxiliary objects related to the attributes of the "State_graph"
        # that need to be stored
        self.get_urgency_vector = Urgency()
        self.get_place_feature_matrix = Place_feature_matrix()

        #Initialize the auxiliary objects related to the attributes of the "State_graph"
        # that do not need to be stored
        get_transition_feature_matrix = Transition_feature_matrix()
        
        # Initialize the auxiliary objects related to the type of the "State_graph" places
        get_places_are_batch_sended_type = Places_are_batch_sended_type()
        get_places_are_machine_waiting_type = Places_are_machine_waiting_type()


        # Build the structural attributes of the "State_graph"
        self.place_to_transition_incidence_matrix = get_place_to_transition_incidence_matrix(places, transitions, pre)
        self.transition_to_place_incidence_matrix = get_transition_to_place_incidence_matrix(places, transitions, post)
        self.place_degree_matrix = get_place_degree_matrix(self.transition_to_place_incidence_matrix)
        self.transition_degree_matrix = get_transition_degree_matrix(self.place_to_transition_incidence_matrix)

        # Build the non-variable attributes of the "State_graph"
        self.place_is_batch_sended_type = get_places_are_batch_sended_type(places)
        self.place_is_machine_waiting_type = get_places_are_machine_waiting_type(places)

        self.transition_feature_matrix = get_transition_feature_matrix(transitions)

        self.current_time = 0
        

    def update(self, marking, patience, temporisation, current_time):
        """
        Update the attributes of the "State_graph" based on the changes that happened on
        the Petri Net's attributes

        Requirements :
        - "marking" must be a "Number of places x 1" torch.tensor containing the marking of each place
        - "patience" must be a "Number of places x 1" torch.tensor containing the patience of each place
        - "temporisation" must be a "Number of places x 1" torch.tensor containing the temporisation of each place
        """

        # Update the " is 'active_batch_sended_type' " info
        self.place_is_active_batch_sended_type = get_active_batch_sended_type_places(
                                                                                    self.place_is_batch_sended_type,
                                                                                    marking
                                                                                    )
        
        # Create the urgency vector
        urgency = self.get_urgency_vector(marking.clone(),
                                        temporisation.clone(),
                                        self.place_to_transition_incidence_matrix.clone(),
                                        self.transition_to_place_incidence_matrix.clone(),
                                        self.place_is_active_batch_sended_type.clone(),
                                        self.place_is_machine_waiting_type.clone())

        # Update the place_feature_matrix based on the current marking, patience, temporisation and urgency
        self.place_feature_matrix = self.get_place_feature_matrix(
                                                                marking,
                                                                patience,
                                                                temporisation,
                                                                urgency
                                                                )
        
        # Update the current time value
        self.current_time = current_time
    

    

    

    


