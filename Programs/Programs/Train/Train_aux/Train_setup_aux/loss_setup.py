from ....General_programs.Loss.Policy_fit_loss import Policy_fit_loss
from ....General_programs.Loss.RL_loss import RL_loss
from ....General_programs.Agent.Build_agent.build_agent import build_agent

def loss_setup(config):
    if config['loss_type'] == 'RL':
        return RL_loss(step_limit = config['step_limit'],
                       temporary_saves_folder = config['temporary_saves_folder'],
                       kl_weight = config['kl_weight'],
                       waiting_time_divergence_weight = config['waiting_time_divergence_weight'])
    
    elif config['loss_type'] == 'Policy_fit':
        target_agent = build_agent(config_file_path = config['target_model_config_path'])

        return Policy_fit_loss(target_agent=target_agent,
                               firing_mse_waiting_mse_importance= config['firing_mse_waiting_mse_importance'])