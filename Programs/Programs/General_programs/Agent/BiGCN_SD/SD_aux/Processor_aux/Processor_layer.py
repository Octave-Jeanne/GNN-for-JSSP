from torch import nn

class BiGCN_process_layer(nn.Module):
    """
    Auxiliary object used in BiGCN_processor that does one BiGCN processing iteration.
    """
    def __init__(self, transition_update_layer, place_update_layer):
        """
        - initialize the nn.Module wise part

        - Store the objects modules used in the forward method : 
           
        Requirements :
        - "transition_update_layer" must be a "Transition_update_layer" object.
        - "place_update_layer" must be a "Place_update_layer" object.
        """

        super().__init__()
        self.transition_update_layer = transition_update_layer
        self.place_update_layer = place_update_layer

    def forward(self, state_graph, transition_feature_matrix, place_feature_matrix): 
        """
        Returns an BiGCN updated version of "transition_feature_matrix" and "place_feature_matrix".

        Requirements :
        - "state_graph" must be a "State_graph".
        - "transition_feature_matrix" must be a "Number of transitions x Number of transition features" sized torch.tensor
        - "place_feature_matrix" must be a "Number of places  x Number of place features" sized torch.tensor
        """  

        # Update the transition feature matrix using a BiGCN transition update layer.
        updated_transition_feature_matrix = self.transition_update_layer(state_graph, place_feature_matrix)

        # Update the place feature matrix using a BiGCN place update layer.
        updated_place_feature_matrix = self.place_update_layer(state_graph, transition_feature_matrix)

        return updated_transition_feature_matrix, updated_place_feature_matrix
