from ...SD_aux.Processor_aux.Transition_update.Transition_update_layer import Transition_update_layer

from ...SD_aux.Processor_aux.Transition_update.TU_aux.Init_transition_transform import Initial_transition_feature_matrix_linear_transformation
from ...SD_aux.Processor_aux.Transition_update.TU_aux.Place_to_transition_mp import Place_to_transition_message_passing

def build_transition_update_layer(in_message_passing_place_feature_number,
                                  out_message_passing_transition_feature_number,
                                  out_initial_transition_feature_number,
                                  activation,
                                  use_bias):
    """
    Builds and returns a Transition_update_layer based on the specifications given as argument.

    Requirements :
    - "in_message_passing_place_feature_number" must be an int corresponding to the number of place feature of the place_feature_matrix that will be given to
    the message passing module.
    - "out_message_passing_transition_feature_number" must be an int corresponding to the number of transition features of the output of the message passing module.
    - "out_initial_place_feature_number" must be an int corresponding to the number of transition features of the place_feature_matrix that 
    will be obtained as output of the initial feature linear transform.
    - "activation" must be a torch.nn activation function.
    """

    # Build the message passing layer
    place_to_transition_message_passing_layer = Place_to_transition_message_passing(in_features_number = in_message_passing_place_feature_number,
                                                                                    out_features_number = out_message_passing_transition_feature_number,
                                                                                    use_bias = use_bias
                                                                                    )
    
    # Build the initial feature update layer
    initial_transition_feature_matrix_linear_transformation_layer = Initial_transition_feature_matrix_linear_transformation(out_feature_number = out_initial_transition_feature_number,
                                                                                                                            use_bias = use_bias)

    # Build and return the Transition_update_layer based on the created message passing layer and initial feature update layer
    return Transition_update_layer(activation = activation,
                                   place_to_transition_message_passing_layer = place_to_transition_message_passing_layer,
                                   initial_transition_feature_matrix_linear_transformation_layer = initial_transition_feature_matrix_linear_transformation_layer)