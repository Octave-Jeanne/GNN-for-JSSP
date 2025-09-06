from torch import nn

class Initial_place_feature_matrix_linear_transformation(nn.Module):
    """
    Auxiliary object used in Place_update_layer to transform the initial place feature matrix of the processed state_graph
    """
    def __init__(self, out_feature_number, in_feature_number = 4, use_bias = False):
        """
        - initialize the nn.Module wise part

        - Create the auxiliary nn.Linear module used in the forward method.

        Requirements :
        - "out_feature_number" must be an int corresponding to the number of place feature of the transformed place feature matrix
        """
        super().__init__()
        self.linear = nn.Linear(in_features = in_feature_number,
                                out_features = out_feature_number,
                                bias = use_bias)

    def forward(self, place_feature_matrix):
        """
        Returns a linear update of "place_feature_matrix".

        Requirements :
        - "place_feature_matrix" must be a "Number of place x in_feature_number" sized torch.tensor.
        """
        
        return self.linear(place_feature_matrix)