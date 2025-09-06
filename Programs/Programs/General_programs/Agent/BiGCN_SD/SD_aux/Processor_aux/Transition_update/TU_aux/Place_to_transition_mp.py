from torch import nn
import torch

class Place_to_transition_message_passing(nn.Module):
    """
    Transition update auxiliary object used to generate a transition feature matrix by doing some message passing over the state_graph
    """

    def __init__(self, in_features_number, out_features_number, use_bias = False):
        """
        - initialize the nn.Module wise part

        - Create the auxiliary modules used in the forward method : 
            - "linear_layer" corresponding to the linear layer used to update the transition features that was obtained by message passing.

        Requirements :
        - "activation" must be a positive activation function from torch.nn
        - "in_features_number" must be an int corresponding to the number of transition features of the transition_feature_matrix
        that was obtain after doing the message passing. 
        - "out_features_number" must be an int corresponding to the number of transition features of the transition_feature_matrix
        obtained ofter using "linear_layer". 
        """

        super().__init__()
        self.linear_layer = nn.Linear(
                                        in_features=in_features_number,
                                        out_features=out_features_number,
                                        bias = use_bias
                                    )


    def forward(self, state_graph, place_feature_matrix):
        """
        Returns a transition feature matrix based on message passing over the state_graph

        Requirements :
        - "state_graph" must be a "State_graph" object.
        - "place_feature_matrix"' must be a "Number of places x Number of place features" sized torch.tensor
        """

        # Get the necessary state_graph attributes and clone them to prevent storing unwanted modifications.
        transition_degree_matrix = state_graph.transition_degree_matrix.clone()
        place_to_transition_incidence_matrix = state_graph.place_to_transition_incidence_matrix.clone()

        # Message passing
        message_passing_normalization_matrix = torch.linalg.inv(transition_degree_matrix + 1)
        transition_feature_matrix = torch.matmul(
                                                message_passing_normalization_matrix,
                                                torch.matmul(place_to_transition_incidence_matrix, place_feature_matrix)
                                                )

        # linear processing
        transition_feature_matrix = self.linear_layer(transition_feature_matrix)
        
        return transition_feature_matrix