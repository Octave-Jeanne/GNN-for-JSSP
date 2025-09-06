def machine_waiting_type_places_urgency(
                                        place_to_transition_incidence_matrix,
                                        transition_to_place_incidence_matrix,
                                        place_is_machine_waiting_type,
                                        urgency):
    
    """
    - Assign the urgency value "-1" to each "machine_waiting" type places
    - Set the incidence info related to the "machine_waiting" type places
    to 0-valued vector to limit unnecessary iterations within the other "Urgency.__call__" 
    related functions

    Returns the updated urgency, place_to_transition_incidence_matrix and transition_to_place_incidence_matrix

    Requirements : 
    - urgency must be a "Number of places x 1" sized torch.tensor corresponding to the current urgency computed tensor
    within the "Urgency.__call__" method.
    - place_to_transition_incidence_matrix must be a "Number of transitions x Number of places" sized torch.tensor 
    corresponding to the place_to_transition_incidence_matrix of the "State_graph" 
    - transition_to_place_incidence_matrix must be a "Number of places x Number of transitions" sized torch.tensor 
    corresponding to the transition_to_place_incidence_matrix of the "State_graph" 
    - place_is_machine_waiting_type must be a "Number of places x 1" boolean sized torch.tensor containing
    the "is 'machine_waiting' type" info of each place
    """

    urgency[place_is_machine_waiting_type] = -1
    place_to_transition_incidence_matrix[:,place_is_machine_waiting_type] = 0
    transition_to_place_incidence_matrix[place_is_machine_waiting_type,:] = 0

    return (
            urgency,
            place_to_transition_incidence_matrix,
            transition_to_place_incidence_matrix
            )