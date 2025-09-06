from torch import nn

from ...SD_aux.Processor_aux.Place_update.PU_aux.Initial_place_transform import Initial_place_feature_matrix_linear_transformation
from ...SD_aux.Processor_aux.Place_update.PU_aux.Transition_to_place_mp import Transition_to_place_message_passing
from ...SD_aux.Processor_aux.Place_update.PU import Place_update_layer



def build_place_update_layer(in_message_passing_transition_feature_number,
                             out_message_passing_place_feature_number,
                             out_initial_place_feature_number,
                             activation,
                             use_bias):
    """
    Builds and returns a Place_update_layer based on the specifications given as argument.

    Requirements :
    - "in_message_passing_transition_feature_number" must be an int corresponding to the number of transition feature of the transition_feature_matrix that will be given to
    the message passing module.
    - "out_message_passing_place_feature_number" must be an int corresponding to the number of place features of the output of the message passing module.
    - "out_initial_place_feature_number" must be an int corresponding to the number of place features of the place_feature_matrix that 
    will be obtained as output of the initial feature linear transform.
    - "activation" must be a torch.nn activation function.
    """

    # Build the message passing layer
    transition_to_place_message_passing_layer = Transition_to_place_message_passing(in_features_number = in_message_passing_transition_feature_number,
                                                                                    out_features_number = out_message_passing_place_feature_number,
                                                                                    use_bias = use_bias)
    
    # Build the initial feature update layer
    initial_place_feature_matrix_linear_transformation_layer = Initial_place_feature_matrix_linear_transformation(out_feature_number = out_initial_place_feature_number,
                                                                                                                  use_bias = use_bias)
    
    # Build and return the Place_update_layer based on the created message passing layer and initial feature update layer
    return Place_update_layer(activation = activation,
                              transition_to_place_message_passing_layer = transition_to_place_message_passing_layer,
                              initial_place_feature_matrix_linear_transformation_layer = initial_place_feature_matrix_linear_transformation_layer)
