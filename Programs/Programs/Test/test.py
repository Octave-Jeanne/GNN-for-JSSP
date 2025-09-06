import lightning as L
import os


from ..Setup.setup import setup
from .Report.report_writer import Report_writer


def test(simulation_run_config_path,
         report_folder_path):
    """
    Run a test phase on the simulation described in "simulation_run_config_path"

    Requirements :
    - "simulation_run_config_path" must be a string corresponding to the path to a simulation config file.
    - "report_folder_path" must be a string corresponding to the path to a folder where all the report and plots will be saved.
    """
    
    # Build the necessary object to run the test phase
    system_manager, simulation_runner = setup(simulation_run_config_path)

    report_folder_name = f'Experiment_{len(os.listdir(report_folder_path))}'
    report_folder_path = os.path.join(report_folder_path, report_folder_name)
    report_writer = Report_writer(report_folder_path = report_folder_path)

    # Put the simulation_runner in "Test" mode
    simulation_runner.prepare_for_test(report_writer = report_writer)

    # Run the test phase using lightning's framework
    trainer = L.Trainer()
    trainer.test(model = simulation_runner, datamodule = system_manager)

