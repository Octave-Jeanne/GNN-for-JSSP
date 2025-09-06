def update_target_upstream_nodes(
                                current_node_type,
                                target_node_type,
                                target_upstream_nodes,
                                is_upstream
                                ):
    """
    Update the is_upstream info of upstream nodes based on the new "is_upstream" info that was obtain
    by searching the upstream node within a path of longer range.
    Returns the updated is_upstream info in the form of a boolean "N x 1" sized tensor with N being:
        - The number of places if "target_node_type" is "place".
        - The number of transitions if "target_node_type" is "transition".

    Requirements :
    - "current_node_type" must be a string with value comprised in the values below :
            -"place"
            -"transition"
    - "target_node_type" must be a string with value comprised in the values below :
            -"place"
            -"transition"
    - "target_upstream_nodes" must be a boolean tensor with size "N x 1" with N being :
        - The number of places if "target_node_type" is "place".
        - The number of transitions if "target_node_type" is "transition".
    - "is_upstream" must be a boolean tensor with size "N x 1" with N being :
        - The number of places if "current_node_type" is "transition".
        - The number of transitions if "current_node_type" is "place".
    """

    # Only update the "is_upstream" info is the new "is_upstream" info is compatible to the
    # current "target_upstream_nodes" info
    if current_node_type != target_node_type:
        return target_upstream_nodes.int() + is_upstream.int()

    return (target_upstream_nodes>0)