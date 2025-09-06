from .Build_aux.get_order_details import get_order_details
from .Build_aux.process_machines import process_machines
from .Build_aux.process_jobs import process_jobs
from ..system import System

def build_system(order_file_path):
    """
    Returns the system described by the config file at "order_file_path"

    Requirements :
    - "order_file_path" must be a yaml file. (see the default file for the format info)
    """

    # Get and formalise the system description
    machines_details, jobs_details, system_name = get_order_details(order_file_path)

    # Process the machine-wise info
    machine_places = process_machines(machines_details)

    # Process the job-wise info
    jobs_places, transitions, pre, post = process_jobs(jobs_details, machine_places)

    # The total list of places is the concatenation of the machine related places
    # and the job related places
    places = machine_places + jobs_places

    # Assign global and type-specific indexes to every nodes of the BiGraph
    for place_index, place in enumerate(places):
        place.assign_index(place_index)
        place.assign_specific_node_type_index(place_index)
    
    for transition_index, transition in enumerate(transitions):
        transition.assign_index(place_index + transition_index)
        transition.assign_specific_node_type_index(transition_index)

    return System(  name = system_name,
                    places = places,
                    transitions = transitions,
                    pre = pre,
                    post = post
                    )