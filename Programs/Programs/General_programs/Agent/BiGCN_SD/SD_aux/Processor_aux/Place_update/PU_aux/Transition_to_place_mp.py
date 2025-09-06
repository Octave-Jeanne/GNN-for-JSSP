from torch import nn
import torch

class Transition_to_place_message_passing(nn.Module):
    """
    Transition update auxiliary object used to generate a place feature matrix by doing some message passing over the state_graph
    """

    def __init__(self, in_features_number, out_features_number, use_bias = False):
        """
        - initialize the nn.Module wise part

        - Create the auxiliary modules used in the forward method : 
            - "linear_layer" corresponding to the linear layer used to update the place features that was obtained by message passing.

        Requirements :
        - "activation" must be a positive activation function from torch.nn
        - "in_features_number" must be an int corresponding to the number of place features of the place_feature_matrix
        that was obtain after doing the message passing. 
        - "out_features_number" must be an int corresponding to the number of place features of the place_feature_matrix
        obtained ofter using "linear_layer". 
        """

        super().__init__()
        self.linear_layer = nn.Linear(
                                        in_features=in_features_number,
                                        out_features=out_features_number,
                                        bias = use_bias
                                    )


    def forward(self, state_graph, transition_feature_matrix):
        """
        Returns a transition place matrix based on message passing over the state_graph

        Requirements :
        - "state_graph" must be a "State_graph" object.
        - "transition_feature_matrix"' must be a "Number of places x Number of transition features" sized torch.tensor
        """

        # Get the necessary state_graph attributes and clone them to prevent storing unwanted modifications.
        place_degree_matrix = state_graph.place_degree_matrix.clone()
        transition_to_place_incidence_matrix = state_graph.transition_to_place_incidence_matrix.clone()
        
        # Message passing
        message_passing_normalization_matrix = torch.linalg.inv(place_degree_matrix + torch.eye(len(place_degree_matrix)))
        place_feature_matrix = torch.matmul(
                                                message_passing_normalization_matrix,
                                                torch.matmul(transition_to_place_incidence_matrix, transition_feature_matrix)
                                                )
        
        # linear processing
        place_feature_matrix = self.linear_layer(place_feature_matrix)
        
        return place_feature_matrix