def get_direct_upstream_nodes(
                        current_node_type,
                        target_node_type,
                        length,
                        place_to_transition_incidence_matrix,
                        transition_to_place_incidence_matrix,
                        node_index
                            ):
    """
    Returns
    - the "is <node> upstream to <node which index is 'node_index'> by a path of length 1 regardless of the node type"
    in the form of a boolean tensor with size :
        - "Number of transitions x 1" if the current_node_type is "place"
        - "Number of places x 1" if the current_node_type is "transition"
    - the updated length of the upstream path for conducting further searches within "Get_specified_upstream_nodes.__call__":
        - length stays unchanged if the direct upstream node type is different from the target node type
        - length decrease by 1 if the direct upstream node type is the same as the target node type

    Requirements :
    - "current_node_type" must be a string corresponding to the node type of the currently considered node. The value must be taken between
        - "place"
        - "transition"
    - "target_node_type" must be a string corresponding to the target nodes type. The value must be taken between
        - "place"
        - "transition"
    - "length" must be either:
        - and int which values corresponds to the length of the desired path to assess whether a node is upstream
        - the string "infinit" which correspond to finding the upstream nodes regardless of the path length.
    - "place_to_transition_incidence_matrix" must be a "Number of transtions x Number of places" sized tensor
        corresponding to the "place_to_transition_incidence_matrix" of the considered "State_graph"
    - "transition_to_place_incidence_matrix" must be a "Number of places x Number of transitions" sized tensor
    corresponding to the "transition_to_place_incidence_matrix" of the considered "State_graph"
    - "node_index" must be an int corresponding to the index of the considered node over which the search is being conducted.
    """

    # Choose the adapted incidence matrix based on the "current_node_type"
    # and update the length
    if current_node_type == "place":
        incidence_matrix = transition_to_place_incidence_matrix

        if target_node_type == "transition" and type(length)==int:
            length = length - 1

    else:
        incidence_matrix = place_to_transition_incidence_matrix

        if target_node_type == "place" and type(length)==int:
            length = length - 1

    # Get the "is <node> upstream by a path of length 1" info in the form of a boolean "N x 1" sized tensor
    # with N being the number of nodes in the opposit type of "current_node_type"
    is_upstream = (incidence_matrix[node_index, :]>0).bool()

    return length, is_upstream