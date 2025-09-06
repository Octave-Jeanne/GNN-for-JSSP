import random as rd

def generate_machines():
    """
    Returns a machine config with a random number of machines in a random number of exemplary
    """
    
    machine_config = {}

    machine_number = rd.randint(2,5)
    for machine_index in range(machine_number):
        machine_name = f'machine{machine_index}'
        machine_quantity = rd.randint(1,3)
        machine_config[machine_name] = machine_quantity
    
    return machine_config
