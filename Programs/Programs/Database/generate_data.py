from .Generate_data_aux.generate_machines import generate_machines
from .Generate_data_aux.generate_jobs import generate_jobs

def generate_data(index):
    name = f'data_{index}'

    machine_config = generate_machines()
    jobs_config = generate_jobs(machine_config)
    
    order = {'name':name,
             'machines': machine_config,
             'jobs': jobs_config}
    
    return order