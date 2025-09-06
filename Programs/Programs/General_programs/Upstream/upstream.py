import torch
from .Upstream_aux.get_specified_upstream_nodes import Get_specified_upstream_nodes
from .Upstream_aux.init_target_upstream_nodes import Init_target_upstream_nodes


class Upstream():
    """
    Auxiliary object meant to find the upstream nodes of a "state_graph" node under some specified constraints
    """
    def __init__(self):
        """
        -Select the hardware over which the output of the
        __call__ method will be assigned.

        - Initialize the auxiliary objects
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Initialize auxiliary objects
        self.init_target_upstream_nodes = Init_target_upstream_nodes()
        self.get_specified_upstream_nodes = Get_specified_upstream_nodes()
    
    def __call__(self,
                current_node_type,
                target_node_type,
                length,
                place_to_transition_incidence_matrix,
                transition_to_place_incidence_matrix,
                node_index
                ):
        """
        Returns the "is <node> upstream to the considered node which index is 'node_index' through a path of length 'length' that only takes the node which type is 'target_node_type' into account"
        info in the form of a "N x 1" sized boolean torch.tensor with N being :
            - The number of places if "target_node_type" is "place"
            - The number of transitions if "target_node_type" is "transition"
        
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

        
        # Initialize the "is <node> upstream to the considered node which index is 'node_index' through a path of length 'length' that only takes the node which type is 'target_node_type' into account"
        # info by a 0-valued torch.tensor with the correct size
        target_upstream_nodes = self.init_target_upstream_nodes(target_node_type,
                                                                place_to_transition_incidence_matrix,
                                                                transition_to_place_incidence_matrix)

        # Get the "is <node> upstream to the considered node which index is 'node_index' through a path of length 'length' that only takes the node which type is 'target_node_type' into account"
        # info
        target_upstream_nodes = self.get_specified_upstream_nodes(current_node_type,
                                                                target_node_type,
                                                                length,
                                                                place_to_transition_incidence_matrix,
                                                                transition_to_place_incidence_matrix,
                                                                node_index,
                                                                target_upstream_nodes)
       
        return (target_upstream_nodes>0).bool()

    

    