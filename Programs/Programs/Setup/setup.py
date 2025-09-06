import yaml
import lightning as L


from ..General_programs.System_manager.system_manager import System_manager
from ..General_programs.Agent.Build_agent.build_agent import build_agent
from ..General_programs.Simulation.Simulation_runner import Simulation_runner

from ..General_programs.System_manager.system_manager import System_manager

def setup(simulation_run_config_path):
    """
    Builds and returns the simulation runner and the system manager
    This function is common to the train and test phase.
    """
    
    with open(simulation_run_config_path, 'r') as simulation_run_config_file:
        simulation_run_config = yaml.safe_load(simulation_run_config_file)

    # Build the system manager
    data_config = simulation_run_config['data']
    system_manager = System_manager(train_database_path = data_config.get("train_database_directory", "No directory given"),
                                    val_database_path = data_config.get("validation_database_directory", "No directory given"),
                                    test_database_path = data_config.get("test_database_directory", "No directory given"),
                                    batch_size = data_config.get('batch_size', 1))

    # Build the agent
    agent_config = simulation_run_config['agent']
    agent = build_agent(agent_config['agent_config_file_path'])
    
    return system_manager, Simulation_runner(agent = agent, step_limit = simulation_run_config.get('step_limit', 100))

