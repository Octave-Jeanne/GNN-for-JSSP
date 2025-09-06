from .get_activation import get_activation
from ...SD_aux.Processor import BiGCN_processor
from .build_bigcn_layer import build_bigcn_layer


#from Programs.General_programs.Agent.BiGCN_based_soft_decision.Build_BiGCN_soft_decision.Build_BiGCN_soft_decision_auxiliary_programs.Auxiliary_programs.build_bigcn_layer import build_bigcn_layer


def build_BiGCN_processor(config, in_initial_place_feature_number = 4, in_initial_transition_feature_number = 2):
    """
    Builds and returns a BiGCN processor according to the specifications in "config".

    Requirements :
    - "config" must be a valid config dictionnary. See the exemple config file fore more info.
    """

    # Get the info from the config
    out_initial_place_feature_number = config['out_initial_place_feature_number']
    out_initial_transition_feature_number = config['out_initial_transition_feature_number']
    out_message_passing_place_feature_number = config['message_passing_place_feature_number']
    out_message_passing_transition_feature_number = config['message_passing_transition_feature_number']
    activation = get_activation(config['activation'])
    depth = config['depth']
    use_bias = config['use_bias']

    # Compute the intermediary parameters values based on the parameters values of specified in the config
    # and the fact that the BiGCN output us obtained by concatenating the output of two subnets. (See BiGCN_processor for more info)
    bigcn_place_out_feature_number = out_initial_place_feature_number + out_message_passing_place_feature_number
    bigcn_transition_out_feature_number = out_initial_transition_feature_number + out_message_passing_transition_feature_number

    # Build as the BiGCN process layers of the model by iterating over "depth" and making sure that
    # the feature numbers are chosen so that the output of one layer is compatible with the input of the next layer.
    BiGCN_process_layers = [build_bigcn_layer(out_initial_place_feature_number = out_initial_place_feature_number,
                                              out_initial_transition_feature_number = out_initial_transition_feature_number,
                                              in_message_passing_place_feature_number = in_initial_place_feature_number,
                                              out_message_passing_place_feature_number = out_message_passing_place_feature_number,
                                              in_message_passing_transition_feature_number = in_initial_transition_feature_number,
                                              out_message_passing_transition_feature_number = out_message_passing_transition_feature_number,
                                              activation = activation,
                                              use_bias = use_bias)]


    for layer_index in range(depth-1):
        BiGCN_process_layers.append(build_bigcn_layer(out_initial_place_feature_number = out_initial_place_feature_number,
                                                    out_initial_transition_feature_number = out_initial_transition_feature_number,
                                                    in_message_passing_place_feature_number = bigcn_place_out_feature_number,
                                                    out_message_passing_place_feature_number = out_message_passing_place_feature_number,
                                                    in_message_passing_transition_feature_number = bigcn_transition_out_feature_number,
                                                    out_message_passing_transition_feature_number = out_message_passing_transition_feature_number,
                                                    activation = activation,
                                                    use_bias = use_bias))
        
    return bigcn_place_out_feature_number, bigcn_transition_out_feature_number, BiGCN_processor(BiGCN_process_layers = BiGCN_process_layers)
