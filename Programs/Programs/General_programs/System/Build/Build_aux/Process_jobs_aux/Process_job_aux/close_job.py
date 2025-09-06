from ...Basis.Nodes import Place, Transition

def close_job(name, upstream_transition, pre, post, deadline):
    """
    Create the Place/Transition job sequence associated to the end of the job.

    Returns the created entities that need to be stored to build the Petri-Net and the State graph.

    Requirements :
    - "name" must be a string corresponding to the job containing "job_waiting".
    - "deadline" must be a float corresponding to the deadline of the job.
    - "machine_name" must be a string corresponding to the name of the machine that is required to perform the process.
    - "pre" must be a "Pre" object.
    - "post" must be a "Post" object.
    - "upstream_transition" must be a "Transition" that corresponds to what is upstream to "job_waiting".

    """

    # Create the last "job_waiting" type "Place" object.
    # and link it to "upstream_transition" by updating "post"
    job_waiting = Place(name = f'{name}_waiting',
                     initial_token_number = 0,
                     place_type = "job_waiting",
                     temporisation = 0)
    
    post.add_edge(place = job_waiting,
                  transition = upstream_transition,
                  weight = 1)
    
    # Create "end_job" Transition and link it to the created "job_waiting"
    # by updating "pre"
    end_job = Transition(name = f'sending_{name}')

    pre.add_edge(place = job_waiting,
                 transition = end_job,
                 weight = 1)

    # Create the "job_done" "Place" object and link it to the created "end_job" "Transition"
    # object by updating "post"
    job_done = Place(name = f'{name}_done',
                     initial_token_number = 0,
                     place_type = "batch_sended",
                     temporisation = deadline)

    post.add_edge(place = job_done,
                 transition = end_job,
                 weight = 1)
    
    
    
    return job_waiting, job_done, end_job, pre, post
