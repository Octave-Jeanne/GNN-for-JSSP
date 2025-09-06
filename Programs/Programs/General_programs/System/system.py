from .Petri_net.petri_net import Petri_net
from .State_graph.state_graph import State_graph

class System():
    """
    System modeling the shop
    """
    def __init__(self,
                name,
                places,
                transitions,
                pre,
                post):
        """
        Buid the System's Petri Net, State Graph and Reward system based on the
        initial conditions given in the arguments.

        Requirements :
        - "name" must be a string corresponding to the name of the system
        - "places" must be a list of "Place" objects.
        - "transitions" must be a list of "Transition" objects.
        - "pre" must be a "Pre" object.
        - "post" must be a "Post" object.
        """

        self.name = name

        self.petri_net = Petri_net(places,
                                    transitions,
                                    pre,
                                    post)

        self.state_graph = State_graph(places,
                                        transitions,
                                        pre,
                                        post)

        self.report_title_line = ['Waiting_time'] + [transition.name for transition in transitions]
        
        # Initialize the system for a new simulation
        self.setup()

    
    def setup(self):
        """
        Initialize the system for a new simulation (re)-initializing its
        "state_graph" and "petri_net"
        """
        self.petri_net.setup()
        self.state_graph.update(marking = self.petri_net.marking,
                                patience = self.petri_net.patience,
                                temporisation = self.petri_net.temporisation,
                                current_time = self.petri_net.current_time)
        


    def update(self, firing_sequence, waiting_time):
        """
        Update the system's "petri_net" and "state_graph" based on the "firing_sequence" and "waiting_time".
        If mode = "train" compute and returns the reward associated with the updated state_graph.

        Requirements :
        - "firing_sequence" must be "Number of transitions x 1" sized binary torch.tensor.
        - "waiting_time" must be a positive float torch.tensor.
        """

        # Update the "perti_net" and the "state_graph"
        self.petri_net.update(firing_sequence = firing_sequence, 
                              waiting_time = waiting_time,
                              is_active_batch_sended_type = self.state_graph.place_is_active_batch_sended_type)
        
        self.state_graph.update(marking = self.petri_net.marking,
                                patience = self.petri_net.patience,
                                temporisation = self.petri_net.temporisation,
                                current_time = self.petri_net.current_time)
        
       
    
    def in_final_state(self):
        """
        Check if the system is in its final state.
        """

        # If no batch sended type place is active then the simulation is over
        return self.state_graph.place_is_active_batch_sended_type.clone().sum() == 0   
        
        
