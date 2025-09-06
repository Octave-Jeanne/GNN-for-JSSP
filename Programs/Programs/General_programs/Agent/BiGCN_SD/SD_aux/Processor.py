from torch import nn

class BiGCN_processor(nn.Module):
    """
    Soft decision auxiliary object used to process the state_graph befor making a decision on the firing seuence 
    and the waiting time
    """

    def __init__(self, BiGCN_process_layers):
        """
        - initialize the nn.Module wise part

        - Stores the auxiliary modules used in the forward method

        Requirements :
        - BiGCN_process_layers must be a list of "BiGCN_process_layer" objects.
        """

        super().__init__()
        self.BiGCN_process_layers = nn.ModuleList(BiGCN_process_layers)

    def forward(self, state_graph):
        """
        Returns a transition feature matrix and a place feature matrix based on a processing of the
        state_graph by all the layers in "BiGCN_process_layers".

        Requirements :
        - "state_graph" must be a "State_graph" object.
        """

        # Get the state_graph necessary attributes and clone them to avoid storing unwanted modifications
        place_feature_matrix = state_graph.place_feature_matrix.clone()
        transition_feature_matrix = state_graph.transition_feature_matrix.clone()

        # Process the state_graph attributes
        for BiGCN_process_layer in self.BiGCN_process_layers:
            transition_feature_matrix, place_feature_matrix = BiGCN_process_layer(state_graph, transition_feature_matrix, place_feature_matrix)
        
        return transition_feature_matrix, place_feature_matrix