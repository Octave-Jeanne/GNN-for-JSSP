def other_places_urgency(upstream,
                        place_is_active_batch_sended_type,
                        temporisation,
                        place_to_transition_incidence_matrix,
                        transition_to_place_incidence_matrix,
                        urgency):
    """
    - Assign urgency value given below to each non "machine_waiting" type places :
        - The place's temporisation or 0 if the place is 'batch_sended' type:
            - temporisation if the place is 'active_batch_sended' type.
            - else 0

        - The temporisation of the 'batch_sended' type place that is downstream relatively to the considered place 
        and does not have a "machine_waiting" type place in the path leading to it.
    
    
    Returns the updated urgency

    Requirements : 
    - upstream must be an 'Upstream' object
    - urgency must be a "Number of places x 1" sized torch.tensor corresponding to the current urgency computed tensor
    within the "Urgency.__call__" method.
    - place_to_transition_incidence_matrix must be a "Number of transitions x Number of places" sized torch.tensor 
    corresponding to the place_to_transition_incidence_matrix of the "State_graph" 
    - transition_to_place_incidence_matrix must be a "Number of places x Number of transitions" sized torch.tensor 
    corresponding to the transition_to_place_incidence_matrix of the "State_graph" 
    - place_is_active_batch_sended_type must be a "Number of places x 1" boolean sized torch.tensor containing
    the "is 'active_batch_sended' type" info of each place
    """

    # Iterate over each place to find the 'is_active_batch_sended' type places
    for place_index, is_active_batch_sended_type_value in enumerate(place_is_active_batch_sended_type):

        if is_active_batch_sended_type_value:
            # Assign its temporisation value to the 'is_active_batch_sended' type place
            # that was found
            urgency_value = temporisation[place_index]

            # Get the 'is <place> upstream to the 'is_active_batch_sended' type place that was found' info on each place
            # Since the path leading to 'machine_waiting' places were removed in the "machine_waiting_type_places_urgency" that was previously called
            # within the "Urgency.__call__" method, there is no need to worry about
            # path containing a 'machine_waiting' type place
            is_upstream = upstream(current_node_type = "place",
                                        target_node_type = "place",
                                        length = "infinit",
                                        place_to_transition_incidence_matrix = place_to_transition_incidence_matrix,
                                        transition_to_place_incidence_matrix = transition_to_place_incidence_matrix,
                                        node_index = place_index)
            
            # Assign the temporisation value of the 'is_active_batch_sended' type place
            # that was found to each of its upstream places which type is not 'machine_waiting'.
            urgency[is_upstream] = urgency_value
    
    return urgency