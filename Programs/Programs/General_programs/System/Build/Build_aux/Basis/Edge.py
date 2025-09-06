class Edge():
    """
    Auxiliary object meant to simplify to computations within "Pre" and "Post" objects.
    This object is meant to be created and used by "Pre" and "Post" objects.
    """

    def __init__(self, upstream_node, downstream_node, weight):
        """
        Store the Edge-wise info. 

        Requirements :
        - "upstream_node" must be either a "Place" or a "Transition".
        - "downstream_node" must be :
            - a "Place" if "upstream_node" is a "Transition".
            - a "Transition" if "upstream_node" is a "Place".
        - "weight" must be an int corresponding to the weight of the edge.
        """
        self.upstream_node = upstream_node
        self.downstream_node = downstream_node
        self.weight = weight