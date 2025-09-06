def step_reward(state_graph):
    """
    Returns the delivery delay respect reward based on the current state_graph.
    """

    # Get the necessary state_graph attributes to compute the reward and clone them to prevent
    # uwanted modifications on them.
    place_is_active_batch_sended_type = state_graph.place_is_active_batch_sended_type.clone()
    place_feature_matrix = state_graph.place_feature_matrix.clone() 
    current_time = state_graph.current_time.clone()

    # Set the reward to 0 because if no job were completed at the current time then there is no reward
    reward = 0
    
    # If a job is completed then the reward is the margin of time between the required delivery time constrain and the
    # actual delivery time.
    for place_index, is_active_batch_sended_type in enumerate(place_is_active_batch_sended_type):
        if is_active_batch_sended_type and (place_feature_matrix[place_index, 0] == 0):

            reward += place_feature_matrix[place_index, 2] - (current_time - place_feature_matrix[place_index, 1])

    return reward

            
