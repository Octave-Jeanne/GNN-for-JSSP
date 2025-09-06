from torch import nn
import torch

class Transition_update_layer(nn.Module):
    """
    Auxiliary object used in BiGCN processing layers to update the transition feature matrix of the state_graph.
    """

    def __init__(self, activation, place_to_transition_message_passing_layer, initial_transition_feature_matrix_linear_transformation_layer):
        """
        - initialize the nn.Module wise part

        - Stores the auxiliary modules used in the forward method : 
            
        Requirements :
        - "activation" must be a positive activation function from torch.nn
        - "place_to_transition_message_passing_layer" must be a "Place_to_transition_message_passing" object.
        - "initial_transition_feature_matrix_linear_transformation_layer" must a "Initial_transition_feature_matrix_linear_transformation" object.
        """

        super().__init__()
        self.activation = activation
        self.place_to_transition_message_passing_layer = place_to_transition_message_passing_layer
        self.initial_transition_feature_matrix_linear_transformation_layer = initial_transition_feature_matrix_linear_transformation_layer
    
    def forward(self, state_graph, place_feature_matrix):
        """
        Returns a BiGCN updated version of "transition_feature_matrix"

        Requirements :
        - "state_graph" must be a "State_graph" object.
        - "place_feature_matrix" must be a " Number of places x Number of place features" sized torch.tensor
        """
        
        # Get the initial transition feature matrix and clone it to prevent storing some unwanted modifications.
        initial_transition_feature_matrix = state_graph.transition_feature_matrix.clone()

        # Do the message passing from the places to the transitions
        aggregated_transitions_neighbourhood_info = self.place_to_transition_message_passing_layer(state_graph, place_feature_matrix)

        # Transforms the initial transiton feature matrix
        updated_transitions_initial_info = self.initial_transition_feature_matrix_linear_transformation_layer(initial_transition_feature_matrix)
        
        # Returns the BiGCN updated transition_feature_matrix
        return self.activation(torch.cat((aggregated_transitions_neighbourhood_info, updated_transitions_initial_info), dim = 1))
  