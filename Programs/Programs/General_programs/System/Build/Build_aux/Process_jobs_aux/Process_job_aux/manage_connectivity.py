from ...Basis.Nodes import Place

def manage_connectivity(name, upstream_transition, post):
    """
    - Create a "job_waiting" type "Place" object.
    - Link it to "upstream_transition" through updating "post".
        - If there is no "upstream_transition" then it means that the created "job_waiting"
        is the first place of a job sequence and should be given 1 token.

    Returns the created "job_waiting" and the updated "post"

    Requirements :
    - "name" must be a string corresponding to the job containing "job_waiting".
    - "upstream_transition" must be a "Transition" or None that corresponds to what is upstream to "job_waiting".
    - "post" must be a "Post" object.
    """

    # If no "upstream_transition" then it means that the created "job_waiting"
    #    is the first place of a job sequence and should be given 1 token.
    if upstream_transition == None:
        job_waiting = Place(name = f'{name}_waiting',
                            initial_token_number = 1,
                            place_type = "job_waiting")
    
    # Else "job_waiting" should be connected to the rest of its job sequence through "upstream_transition"
    else:
        job_waiting = Place(name = name,
                            initial_token_number = 0,
                            place_type = "job_waiting")
    
        post.add_edge(place = job_waiting,
                      transition = upstream_transition,
                      weight = 1)
    
    return job_waiting, post