from .Process_job_aux.process_process import process_process
from .Process_job_aux.close_job import close_job

def process_job(job_details, machine_places, pre, post):
    """
    Create the Place/Transition sequence corresponding to the job described 
    by "job_details"

    Returns the list of created places, transitions and the updated "pre" and "post". 

    Requirements :
    - "job_details" must be a list containing the info of the job with the format
    [<job_name> (str), <deadline> (float) , <process description> (list), ...,  <process description> (list)]
    - "machine_places" must be the list of all the "waiting_machine" type "Place" objects.
    - "pre" must be a "Pre" object.
    - "post" must be a "Post" object.
    """

    # Initialize the "job_places" and "job_transitions" lists
    job_places = []
    job_transitions = []

    # Get the job name and its deadline
    job_name = job_details.pop(0)
    deadline = job_details.pop(0)

    # Build the job Place/Transition sequence by iterating over the
    # description of the job's processes
    upstream_transition = None
    for process in job_details:
        # Build the process Place/Transition sequence
        job_waiting, job_in_process, launching_job, upstream_transition, pre, post = process_process(job_name, process, machine_places, pre, post, upstream_transition)

        # Update the job's places and transitions list with the one created in the process sequence  
        job_places += [job_waiting, job_in_process]
        job_transitions += [launching_job, upstream_transition]

    # Once all processes have been processed, close the job sequence.
    job_waiting, job_done, end_job, pre, post = close_job(job_name, upstream_transition, pre, post, deadline)

    # Update the job's places and transitions list with the one created in the close_job sequence  
    job_places += [job_waiting, job_done]
    job_transitions += [end_job]
    return job_places, job_transitions, pre, post


    