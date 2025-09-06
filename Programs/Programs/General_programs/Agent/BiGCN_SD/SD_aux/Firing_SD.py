from torch import nn

class Firing_soft_decision(nn.Module):
    """
    Sotf decision auxiliary object used to generate a firing sequence from the transition_feature_matrix of the
    state_graph that was processed by the BiGCN
    """

    def __init__(self, in_features_number, out_features_number = 1, activation = nn.Sigmoid(), use_bias = True):
        """
        - initialize the nn.Module wise part

        - Create the auxiliary modules used in the forward method : 
            - "activation" corresponding as the activation function used.
            - "linear" corresponding to the linear layer used.

        Requirements :
        - "in_features_number" must be an int corresponding to the number of transition features of the transition_feature_matrix
        that will be given as argument of the forward. 
        """

        super().__init__()
        self.linear = nn.Linear(
                                in_features = in_features_number,
                                out_features = out_features_number,
                                bias = use_bias
                                )

        self.activation = activation

    def forward(self, transition_feature_matrix):
        """
        Returns a firing sequence based on "transition_feature_matrix"

        Requirements :
        - "transition_feature_matrix" must be a "Number of places x in_features_number" sized torch.tensor.
        """
        
        return self.activation(self.linear(transition_feature_matrix))