import random as rd

from .generate_processes import generate_processes

def generate_jobs(machine_config, job_number_inf = 1, job_number_sup = 5, deadline_margin_inf = 0, deadline_margin_sup = 3):
    """
    Returns a random job_config where:
    - The processes are randomly linked to the machines of "machine_config"
    - The deadline is the sum of the durations and a random margin
    """
    jobs_config = {}

    #Generate a random number of jobs over which to iterate
    job_number = rd.randint(job_number_inf, job_number_sup)
    for job_index in range(job_number):
        job_name = f'Job{job_index}'
        jobs_config[job_name] = {}

        # Generate a random number of processes_config
        processes_config = generate_processes(machine_config)

        # Update the job_config based on the generated processes_config
        deadline = 0
        for process_name in processes_config.keys():
            deadline += processes_config[process_name]["duration"] + rd.randint(deadline_margin_inf, deadline_margin_sup)

            jobs_config[job_name][process_name] = processes_config[process_name]


        jobs_config[job_name]['deadline'] = deadline
    
    return jobs_config

        
        

        

