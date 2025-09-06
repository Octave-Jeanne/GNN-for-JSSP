from torch import nn
import torch

class Waiting_time_soft_decision(nn.Module):
    """
    Sotf decision auxiliary object used to generate a waiting time value
    """

    def __init__(self,
                activation,
                place_in_features_number,
                transition_in_features_number,
                place_out_features_number = 1,
                transition_out_features_number = 1,
                overall_in_features_number = 1,
                overall_out_features_number = 1,
                use_bias = True):
        """
        - initialize the nn.Module wise part

        - Create the auxiliary modules used in the forward method : 
            - "activation" corresponding as the activation function used.
            - "place_linear" corresponding to the linear layer used to update the place features.
            - "transition_linear" corresponding to the linear layer to update the transition features.
            - "overall_linear" corresponding to the linear layer used to compute the waiting_time based on the update transition and place features.

        Requirements :
        - "activation" must be a positive activation function from torch.nn
        - "place_in_features_number" must be an int corresponding to the number of place features of the place_feature_matrix
        that will be given as argument of the forward. 
        - "transition_in_features_number" must be an int corresponding to the number of transition features of the transition_feature_matrix
        that will be given as argument of the forward. 
        """

        super().__init__()

        self.activation = activation

        self.overall_linear = nn.Linear(
                                    in_features = overall_in_features_number,
                                    out_features = overall_out_features_number,
                                    bias = use_bias
                                    )

        self.place_linear = nn.Linear(
                                    in_features = place_in_features_number,
                                    out_features = place_out_features_number,
                                    bias = use_bias
                                    )

        self.transition_linear = nn.Linear(
                                    in_features = transition_in_features_number,
                                    out_features = transition_out_features_number,
                                    bias = use_bias
                                    )

    def forward(self, place_feature_matrix, transition_feature_matrix):
        """
        Returns a waiting time based on "place_feature_matrix" and "transition_feature_matrix"

        Requirements :
        - "place_feature_matrix" must be a "Number of places x place_in_features_number" sized torch.tensor.
        - "transition_feature_matrix" must be a "Number of places x transition_in_features_number" sized torch.tensor.
        """

        # Compute the place related term that will be used to compute the waiting time
        place_feature_term = torch.sum(self.activation(self.place_linear(place_feature_matrix)))

        # Compute the transition related term that will be used to compute the waiting time
        transition_feature_term = torch.sum(self.activation(self.transition_linear(transition_feature_matrix)))

        # Compute the waiting time based on the place and transition terms
        waiting_time = (place_feature_term + transition_feature_term)
        waiting_time = self.activation(self.overall_linear(waiting_time.unsqueeze(0)))
        return waiting_time

