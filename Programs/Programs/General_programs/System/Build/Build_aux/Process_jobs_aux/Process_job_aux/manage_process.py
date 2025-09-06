from ...Basis.Nodes import Place, Transition

def manage_process(name, duration, machine_name, machine_places, pre, post, job_waiting):
    """
    Create the Place/Transition sequence corresponding to the process described by the arguments.

    Returns :
    - the created entities that should be added to the "places" and "transitions" list that 
    will be used to create the Petri-Net and the State_graph.
    - the updated "pre" and "post" functions.

    Requirements :
    - "name" must be a string corresponding to the job containing "job_waiting".
    - "duration" must be a float correspinding to the duration of the process.
    - "machine_name" must be a string corresponding to the name of the machine that is required to perform the process.
    - "machine_places" must be the list of all "machine_waiting" type "Place" objects.
    - "pre" must be a "Pre" object.
    - "post" must be a "Post" object.
    - "job_waiting" must be a "Place" object corresponding to the "job_wainting" type place that is
    directly upstream to the process.
    """ 
    # Create the transition corresponding to the process sequence
    launching_job = Transition(name = f'launching_{name}_machine_{machine_name}')
    finishing_job = Transition(name = f'finishing_{name}_machine_{machine_name}')

    # Create the place between the "launching_job" and "finishing_job"
    job_in_process = Place(name = f'{name}_in_process',
                                initial_token_number = 0,
                                place_type = "job_in_process",
                                temporisation = duration)
    
    # Find the "machine_waiting" type place corresponding to the machine that is 
    # required to perform the process by iterating over the "machine_places" list.
    for machine in machine_places:

        # Once the machine is found link it to "launching_job" and "finishing_job" by updating the
        # "pre" and "post" objects.
        # Link "launching_job" and "finishing_job" to "job_in_process" in the meantime by updating the
        # "pre" and "post" objects.
        
        if machine.name == machine_name:
            pre.add_edge(place = job_waiting,
                         transition = launching_job,
                         weight =  1)
            
            pre.add_edge(place = machine,
                         transition = launching_job,
                         weight =  1)
    
            

            post.add_edge(place = job_in_process,
                          transition = launching_job,
                          weight = 1)
            
            pre.add_edge(place = job_in_process,
                         transition = finishing_job,
                         weight = 1)

            post.add_edge(place = machine,
                          transition = finishing_job,
                          weight = 1)
            
            # The connection of "finishing_job" with the next waiting job will be done within "manage_connectivity" or "close_job"
            # depending on whether this process is the last of the job sequence.
    
    return job_in_process, launching_job, finishing_job, pre, post
      