
class Node ():
    """
    Parent of "Place" and "Transition"
    Object used to manipulate Node-wise information to build the
    system easely
    """
    def __init__(self, name):
        """
        Assign a name to the node for debugging
        """
        self.name = name

    def assign_index(self, index):
        """
        Assign a global index to the node in the context of ordering the set of nodes of the system. 
        This method is meant to be called after all the system's nodes and edges were created.
        """
        self.index = index

    def assign_specific_node_type_index(self, index):
        """
        Assign a specific index to the node in the context of ordering the set of nodes of the system. 
        This method is meant to be called after all the system's nodes and edges were created.
        The specific index corresponds to :
        - The place index of the node if the node is a "Place" object.
        - The transition index of the node if the node is a "Transition" object.
        """
        self.specific_node_type_index = index


class Place(Node):
    """
    Child of "Node"
    Object used to manipulate Place-wise information to build the
    system easely
    """
    def __init__(self, name, initial_token_number, place_type, temporisation = 0, patience = 0):
        """
        - Initialize the Node-wise info
        - Store the Place-wise info :
            - "place_type" being the type of the place in the framework defined in the report. It must be a
            string which value is between :
                - "machine_waiting"
                - "batch_sended"
                - "job_waiting"
                - "job_in_process"
            -  "token" being an int corresponding to the initial marking of the place. 
            - "temporisation" being a float corresponding to the temporisation of the place.
            - "patience" being a float crresponding to the initial patience of the place.
        """

        # Initialize the Node-wise info
        super().__init__(name)

        # Store the Place-wise info
        self.place_type = place_type
        self.token = initial_token_number
        self.temporisation = temporisation
        self.patience = patience

    



class Transition(Node):
    """
    Child of "Node"
    Object used to manipulate Transition-wise information to build the
    system easely
    """
    def __init__(self, name):
        """
        - Initialize the Node-wise info
        - Initialize the Transiton-wise info :
            - "upstream_places" will be a list containing all the upstream places of the transition.
            This info will be added when processing the "Pre" object.
            - "downstream_places" will be a list containing all the downstream places of the transition.
            This info will be added when processing the "Post" object.

        """
        super().__init__(name)
        self.upstream_places = []
        self.downstream_places = []