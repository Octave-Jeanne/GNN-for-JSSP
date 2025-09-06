from .Get_details_aux.get_machines_details_from_order_dictionnary import get_machines_details_from_order_dictionnary
from .Get_details_aux.get_jobs_details_from_order_dictionnary import get_jobs_details_from_order_dictionnary

import yaml

def get_order_details(order_file_path):
    """
    Read the order config file at "order_file_path" and extract its info.
    Return the info in the format of a list concerning the available machines and a list concerning the jobs that need to be done.
    """
    with open(order_file_path, 'r') as order_file:
        order = yaml.safe_load(order_file)
        machines_details = get_machines_details_from_order_dictionnary(order)
        jobs_detail = get_jobs_details_from_order_dictionnary(order)
        system_name = order['name']
    return machines_details, jobs_detail, system_name