from .manage_connectivity import manage_connectivity
from .manage_process import manage_process


def process_process(job_name, process, machine_places, pre, post, upstream_transition = None):
    """
    Create a Place/Transition sequence corresponding to the process defined by the arguments.
    Returns the created entities that need to be stored for building the Petri-Net and the State graph.

    Requirements :
    - "job_name" must be a string corresponding to the job containing "job_waiting".
    - "process" must be a list containing the necessary info to defined the process with the format 
    [<process_name> (str) , <required_machine_name> (str) , <duration> (float)]
    - "machine_places" must be the list of all "machine_waiting" type "Place" objects.
    - "pre" must be a "Pre" object.
    - "post" must be a "Post" object.
    - "upstream_transition" must be a "Transition" object corresponding to the "finishing_job" type transition that is
    directly upstream to the process.
    """
    # Get the info from "process"
    name = f'{job_name}_{process[0]}'
    machine_name = process[1]
    duration = process[2]

    # Create the upstream "job_waiting" type "Place" object that is upstream
    # to the process sequence that will be created and connect it to the existing upstream job sequence.
    job_waiting, post = manage_connectivity(name, upstream_transition, post)

    # Create the job sequence associated to "process"
    job_in_process, launching_job, finishing_job, pre, post = manage_process(name, duration, machine_name, machine_places, pre, post, job_waiting)

    return job_waiting, job_in_process, launching_job, finishing_job, pre, post

    