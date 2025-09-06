import torch
import numpy as np

class Transition_feature_matrix():
    """
    Auxiliary object to build the "State_graph".
    Build the "transition_feature_matrix" of the "State_graph"
    accordingly to what is written in the report
    """

    def __init__(self):
        """
        Select the hardware over which the output of the
        __call__ method will be assigned.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def __call__(self, transitions, feature_number = 2):
        """
        This method is only meant to be called once within the
        __init__ method of the "State_graph" because the transition feature matrix doesn't change
        throughout the simulation

        Returns a "Number of transitions x 2" torch.tensor containing :
         - the number of upstream nodes of each transition in the first column
         - the number of downstrem nodes of each transition in the second column
        
        Requirements :
        - transitions must be a list of "Transition" objects.

        """

        # Initialize the transition_feature_matrix as a 0-valued array
        transition_feature_matrix = np.zeros((len(transitions), feature_number))

        # Build the transition_feature_matrix by iterating over each transition
        for transition_index, transition in enumerate(transitions):
            transition_feature_matrix[transition_index, 0] = len(transition.upstream_places)
            transition_feature_matrix[transition_index, 1] = len(transition.downstream_places)

        return torch.tensor(transition_feature_matrix, dtype = torch.float32, device = self.device)

      