from .Get_info_aux.process_first_line import process_first_line
from.Get_info_aux.process_line import process_line
from .Get_info_aux.processes_to_jobs_dicts import processes_to_jobs_dict

def get_report_info(report_file_path):
    with open(report_file_path, 'r') as report_file:
        content = report_file.readlines()
    
    processes, machine_names = process_first_line(content[0])
    
    time = 0
    for line in content[1:]:
        time, processes = process_line(time, processes, line)

    return processes_to_jobs_dict(processes), machine_names
    

