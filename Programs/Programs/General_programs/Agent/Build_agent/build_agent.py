import yaml
import torch

from ..Dummy_SD.SD import Soft_decision as Dummy_agent_soft_decision
from ..BiGCN_SD.Build.build_BiGCN_soft_decision import build_soft_decision
from ..Hard_decision.HD import Hard_decision
from ..agent import Agent
from ...Simulation.Simulation_runner import Simulation_runner


def build_agent(config_file_path):
    """
    Build and returns an Agent object according to the specifications in the file at "config_file_path"
    """

    # Read the config file and load it into a dictionnary
    with open(config_file_path, 'r') as config_file:
        config = yaml.safe_load(config_file)
    
    # Return the existing agent given in the config if it requires to use one
    if config.get("Use_existing_agent", False):
        simulation = Simulation_runner.load_from_checkpoint(checkpoint_path = config['existing_agent_file_path'])
        return simulation.agent

    # Build the soft decision
    elif config.get("Dummy_agent", False):
        soft_decision = Dummy_agent_soft_decision()

    else:
        soft_decision = build_soft_decision(config)
    
    # Build the hard decision
    hard_decision = Hard_decision()

    # Build and return the agent based on the soft and the hard decision that were created
    return Agent(soft_decision = soft_decision,
                 hard_decision = hard_decision)