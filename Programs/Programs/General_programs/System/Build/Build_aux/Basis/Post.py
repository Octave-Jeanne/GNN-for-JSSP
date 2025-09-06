from .Edge import Edge

class Post():
    """
    Auxiliary object meant to build the Petri-Net and the State_graph easely
    """
    def __init__(self):
        """
        Create a list that will we used to store all the edges defining the "Post" function
        of the Petri Net
        """
        self.edges = []

    def add_edge(self, place, transition, weight):
        """
        Update the edges list with a new edge defined by the arguments of the method.

        Requirements :
        - "place" must be a "Place" object.
        - "transition" must be a "Transition" object.
        - "weight" must be an int corresponding to the weight of the edge from "transition" to "place".
        """

        # Update the edge list
        self.edges.append(
                        Edge(upstream_node=transition,
                               downstream_node =  place,
                               weight = weight   
                        ))
        
        # Update the info of the transition concerned by the edge
        transition.downstream_places.append(place)
    
    def __call__(self, place, transition):
        """
        Returns :
        - the weight of the edge linking "transition" to "place" if it exists.
        - else 0

        Requirements :
        - "place" must be a "Place" object.
        - "transition" must be a "Transition" object.
        """

        # Search for the edge linking "transition" to "place"
        for edge in self.edges:

            # If the edge exists return its weight
            if edge.upstream_node.index == transition.index and edge.downstream_node.index == place.index:
                return edge.weight
            
        # If the edge does not exist return 0
        return 0