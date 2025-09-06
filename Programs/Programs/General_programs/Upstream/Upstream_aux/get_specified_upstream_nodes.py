import torch

from .Get_upstream_aux.get_direct_upstream_nodes import get_direct_upstream_nodes
from .Get_upstream_aux.update_target_upstream_nodes import update_target_upstream_nodes

class Get_specified_upstream_nodes():
    """
    Auxiliary object meant to be used in "Upstream.__call__"
    """
     
    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self,
                current_node_type,
                target_node_type,
                length,
                place_to_transition_incidence_matrix,
                transition_to_place_incidence_matrix,
                node_index,
                target_upstream_nodes):
        """
        Returns the "<node> is upstream to the node which index was given as argument" info
        for all node which type is the same as the target type and which are upstream with a connection
        through a path of the length given as argument.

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
        - "target_upstream_nodes" must be a boolean tensor with size "N x 1" with N being :
            - The number of places if "target_node_type" is "place".
            - The number of transitions if "target_node_type" is "transition". 
        """

        # There is no path of length 0 so if length = 0 returns the "target_upstream_nodes" that were found
        if length == 0:
            return target_upstream_nodes

        #Else:
        
        # Get the "is <node> upstream to the considered node with a path of length 1 regardless of the node type" info
        # and update the length criterion of the upstream nodes search
        length, is_upstream = get_direct_upstream_nodes(current_node_type,
                                                            target_node_type,
                                                            length,
                                                            place_to_transition_incidence_matrix,
                                                            transition_to_place_incidence_matrix,
                                                            node_index)

        # Update the "target_upstream_nodes" that were found based on the "is_upstream" that has just been computed
        target_upstream_nodes = update_target_upstream_nodes(current_node_type,
                                                                target_node_type,
                                                                target_upstream_nodes,
                                                                is_upstream)

        # Proceed to find all the target upstream nodes of the upstream nodes that were found
        # Update the current_node_type to the node type of the upstream nodes that were found
        if current_node_type == "place":
            current_node_type = "transition"

        else :
            current_node_type = "place"

        # Search the target upstream nodes of the upstream nodes that were found
        for upstream_nodes_index, is_upstream_value in enumerate(is_upstream):

            # Only the nodes that are upstream are concerned by the search
            if is_upstream_value:
                
                # The operation to find all the target upstream nodes is "self.__call__" but applied to a different "node_index" and a different "current_node_type"
                target_upstream_nodes = self.__call__(current_node_type,
                                                                        target_node_type,
                                                                        length,
                                                                        place_to_transition_incidence_matrix,
                                                                        transition_to_place_incidence_matrix,
                                                                        upstream_nodes_index,
                                                                        target_upstream_nodes)
        
        return target_upstream_nodes






    

    
    