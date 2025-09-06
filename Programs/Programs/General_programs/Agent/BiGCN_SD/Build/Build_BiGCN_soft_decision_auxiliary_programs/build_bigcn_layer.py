from .build_place_update_layer import build_place_update_layer
from .build_transition_update_layer import build_transition_update_layer
from ....BiGCN_SD.SD_aux.Processor_aux.Processor_layer import BiGCN_process_layer

def build_bigcn_layer(out_initial_place_feature_number,
                      out_initial_transition_feature_number,
                      in_message_passing_place_feature_number,
                      out_message_passing_place_feature_number,
                      in_message_passing_transition_feature_number,
                      out_message_passing_transition_feature_number,
                      activation,
                      use_bias):
    """
    Builds and returns a BiGCN_process_layer object based on the specification in the argument.

    Requirements :
    - "out_initial_place_feature_number" must be an int corresponding to the number of place features of the place_feature_matrix that 
    will be obtained as output of the initial feature linear transform of build_place_update_layer.
    - "out_initial_transition_feature_number" must be an int corresponding to the number of transition features of the transition_feature_matrix that 
    will be obtained as output of the initial feature linear transform of build_transition_update_layer.
    - "in_message_passing_place_feature_number" must be an int corresponding to the number of place feature of the place_feature_matrix that will be given to
    the transition_update_layer's message passing module.
    - "out_message_passing_place_feature_number" must be an int corresponding to the number of place features of the output of the place_update_layer's message passing module.
    - "in_message_passing_transition_feature_number" must be an int corresponding to the number of transition feature of the transition_feature_matrix that will be given to
    the place_update_layer's message passing module.
    - "out_message_passing_transition_feature_number" must be an int corresponding to the number of transition features of the output of the transition_update_layer's message passing module.
    - "activation" must be a torch.nn activation function.
    """
    
    # Build the transition update layer
    transition_update_layer = build_transition_update_layer(in_message_passing_place_feature_number,
                                                            out_message_passing_transition_feature_number,
                                                            out_initial_transition_feature_number,
                                                            activation,
                                                            use_bias)
    
    # Build the place update layer
    place_update_layer = build_place_update_layer(in_message_passing_transition_feature_number,
                                                  out_message_passing_place_feature_number,
                                                  out_initial_place_feature_number,
                                                  activation,
                                                  use_bias)

    # Build and return the BiGCN_process_layer module using the created "transition_update_layer" and "place_update_layer"
    return BiGCN_process_layer(transition_update_layer = transition_update_layer,
                               place_update_layer = place_update_layer)