import random as rd

def generate_processes(machine_config, process_number_inf = 1, process_number_sup = 5):
    processes_config = {}

    # Get the machine names
    machine_names = list(machine_config.keys())

    #Generate a random number of processes over which to iterate
    processes_number = rd.randint(process_number_inf, process_number_sup)

    for process_index in range(processes_number):
        process_name = f'process-{process_index + 1}'
        order = process_index + 1
        machine = rd.sample(machine_names, 1)[0]
        duration = rd.randint(1,8)

        processes_config[process_name] = {"order" : order,
                                          "machine" :  machine,
                                          "duration" : duration}
    
    return processes_config