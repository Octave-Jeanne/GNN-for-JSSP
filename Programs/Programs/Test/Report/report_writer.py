import os
import csv

from .report_writer_aux.plot_gantt import plot_gantt

class Report_writer():
    """
    Object used in the "Test" mode to keep track of the simulation and plot its Gantt diagram when it ends.
    """

    def __init__(self, report_folder_path):
        """
        Create the folder where the simulations reports will be written.

        Requirements :
        - "report_folder_path" must be a string corresponding to a valid directory.
        """

        # Store the directory and create it if it does not exist.
        self.report_folder_path = report_folder_path
        os.makedirs(report_folder_path, exist_ok=True)


    def create_report(self, system_name, report_title_line):
        """
        - Create the report file associated to the simulation running on "system_name".

        - Write the first row with "Waiting_time" and the transition names.

        Requirements :
        - "report_title_line" must be a list of strings.
        """

        # Get the report file directory
        report_file_path = os.path.join(self.report_folder_path, f'{system_name}.csv')

        # Create the report file and write its first row
        with open(report_file_path, mode = 'w', newline='') as report_file:
            writer = csv.writer(report_file)
            writer.writerow(report_title_line)
    
    def update_report(self, system_name, waiting_time, hard_firing_sequence):
        """
        Update the info contained in the report file.
        """

        # Get the report file directory
        report_file_path = os.path.join(self.report_folder_path, f'{system_name}.csv')

        # Add the new info to the report file
        with open(report_file_path, mode = 'a', newline='') as report_file:
            line = [waiting_time.clone().detach().item()]
            for transition_fired in hard_firing_sequence:
                line += [transition_fired.clone().detach().item()]
            
            writer = csv.writer(report_file)
            writer.writerow(line)

    def plot_report(self, system_name):
        plot_gantt(self.report_folder_path, system_name)