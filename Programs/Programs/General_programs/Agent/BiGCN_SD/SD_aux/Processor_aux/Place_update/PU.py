from torch import nn
import torch

class Place_update_layer(nn.Module):
    """
    Auxiliary object used in BiGCN processing layers to update the place feature matrix of the state_graph.
    """
    def __init__(self, activation, transition_to_place_message_passing_layer, initial_place_feature_matrix_linear_transformation_layer):
        """
        - initialize the nn.Module wise part

        - Stores the auxiliary modules used in the forward method : 
            
        Requirements :
        - "activation" must be a positive activation function from torch.nn
        - "transition_to_place_message_passing_layer" must be a "Transition_to_place_message_passing" object.
        - "initial_place_feature_matrix_linear_transformation_layer" must a "Initial_place_feature_matrix_linear_transformation" object.
        """

        super().__init__()
        self.activation = activation
        self.transition_to_place_message_passing_layer = transition_to_place_message_passing_layer
        self.initial_place_feature_matrix_linear_transformation_layer = initial_place_feature_matrix_linear_transformation_layer
    
    def forward(self, state_graph, transition_feature_matrix):
        """
        Returns a BiGCN updated version of "transition_feature_matrix"

        Requirements :
        - "state_graph" must be a "State_graph" object.
        - "transition_feature_matrix" must be a " Number of transitions x Number of transition features" sized torch.tensor
        """

        # Get the initial place feature matrix and clone it to prevent storing some unwanted modifications.
        initial_place_feature_matrix = state_graph.place_feature_matrix.clone()

        # Do the message passing from the transitions to the places
        aggregated_places_neighbourhood_info = self.transition_to_place_message_passing_layer(state_graph, transition_feature_matrix)

        # Transforms the initial place feature matrix
        updated_places_initial_info = self.initial_place_feature_matrix_linear_transformation_layer(initial_place_feature_matrix)
        
        # Returns the BiGCN updated place_feature_matrix
        return self.activation(torch.cat((aggregated_places_neighbourhood_info, updated_places_initial_info), dim = 1))
