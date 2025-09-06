import yaml

from .Build_BiGCN_soft_decision_auxiliary_programs.build_BiGCN_processor import build_BiGCN_processor
from .Build_BiGCN_soft_decision_auxiliary_programs.get_activation import get_activation
from ..SD_aux.Firing_SD import Firing_soft_decision
from ..SD_aux.Waiting_time_SD import Waiting_time_soft_decision
from ..SD import Soft_decision

def build_soft_decision(config):
    """
    Returns a BiGCN based soft decision module with the configuration specified in the file at "config_file_path".

    Requirements :
    - "config_file_path" must be a string corresponding to a valid BiGCN_based soft decision config.
    """


    # Build the BiGCN based processor and get the out feature size to ensure compatibility between its output and
    # "Waiting_time_soft_decision" and "Firing_soft_decision" 
    bigcn_place_out_feature_number, bigcn_transition_out_feature_number, bigcn = build_BiGCN_processor(config['BiGCN'])

    # Build the Waiting_time_soft_decision module
    waiting_time_soft_decision_activation = get_activation(config['waiting_time_soft_decision']['activation'])
    waiting_time_soft_decision = Waiting_time_soft_decision(activation = waiting_time_soft_decision_activation,
                                                            place_in_features_number = bigcn_place_out_feature_number,
                                                            transition_in_features_number = bigcn_transition_out_feature_number,
                                                            use_bias = config['waiting_time_soft_decision']['use_bias'])
    
    # Build the Firing_soft_decision module
    firing_soft_decision = Firing_soft_decision(in_features_number = bigcn_transition_out_feature_number,
                                                use_bias = config['firing_soft_decision']['use_bias'])

    # Build and return the Soft decision module
    return Soft_decision(waiting_time_soft_decision = waiting_time_soft_decision, 
                         firing_soft_decision = firing_soft_decision,
                         BiGCN_processor = bigcn)
