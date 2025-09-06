import os
import matplotlib.pyplot as plt

from .get_report_info import get_report_info
from .generate_machine_colors import generate_machine_colors

def plot_gantt(report_folder_path, system_name):
    report_file_path = os.path.join(report_folder_path, f'{system_name}.csv')

    jobs_dict, machine_names = get_report_info(report_file_path)
    machine_colors = generate_machine_colors(machine_names)

    fig, ax = plt.subplots()

    # Iterate over jobs and their processes to plot
    for job_name in jobs_dict.keys():

        for process_dict in jobs_dict[job_name]:
            ax.barh(job_name, process_dict["duration"], left=process_dict["start"],
                    color=machine_colors[process_dict["machine"]], edgecolor="black", label=process_dict["machine"])

    # Set labels and title
    ax.set_xlabel('Time (h)')
    ax.set_title(f'{system_name} - Job Shop Scheduling Gantt Chart')

    # Avoid duplicate legends
    handles, labels = ax.get_legend_handles_labels()
    unique_labels = dict(zip(labels, handles))
    ax.legend(unique_labels.values(), unique_labels.keys(), title="Machines")
    ax.grid(axis='x', linestyle='--', color='gray', alpha=0.7)

    plt.show()

