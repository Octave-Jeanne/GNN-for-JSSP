from .get_info_from_name import get_info_from_name
from .process import Process

def process_first_line(line):
    """
    Read the first row of the report file and extract all of its processes in the form of a "Process" object.

    Returns the list of extracted processes.

    Requirements :
    - "row" must be a string corresponding to the first row of a .csv file read using open().
    """
    
    line = line.strip('\n').split(',')
    machine_names = []
    processes = []
    for transition_index, transition_name in enumerate(line[1:]):
        relevant_transition, job_name, process_name, machine_name, launch_index, end_index = get_info_from_name(transition_index, transition_name)

        if relevant_transition:
            if machine_name not in machine_names:
                machine_names.append(machine_name)

            if launch_index != -1:
                processes.append(Process(job_name = job_name,
                                         process_name = process_name,
                                         machine_name = machine_name,
                                         launch_index = launch_index))
            
            else:
                for process in processes:
                    if process.job_name == job_name and process.process_name == process_name:
                        process.assign_end_index(end_index)
    
    return processes, machine_names


        