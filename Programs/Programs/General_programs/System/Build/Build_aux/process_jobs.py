from .Process_jobs_aux.process_job import process_job
from .Basis.Pre import Pre
from .Basis.Post import Post

def process_jobs(jobs_details, machine_places):
    """
    Create all the "Place" and "Transition" objects related to the jobs constituting the Petri Net
    Connect them through "pre" and "post"

    Returns the list of created entities needed to build the Petri Net and the State graph.

    Requirements :
    - "jobs_details" must be a list containing the description of each job that needs to be done.
    - "machine_places" must be the list of all "machine_waiting" type "Place" objects.
    """

    # Initialize the entities needed to build the Petri Net and the State graph
    pre = Pre()
    post = Post()
    jobs_places = []
    transitions = []

    # Update these entity by processing each job through their description in "jobs_details"
    for job_details in jobs_details:
        job_places, job_transitions, pre, post = process_job(job_details, machine_places, pre, post)
        jobs_places += job_places
        transitions += job_transitions

    
    return jobs_places, transitions, pre, post