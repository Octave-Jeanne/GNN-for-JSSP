def get_info_from_name(transition_index, transition_name):
    transition_name = transition_name.split('_')

    transition_type = transition_name[0]

    if transition_type in ['launching', 'finishing']:
        relevant_transition = True
        job_name = transition_name[1]
        process_name = transition_name[2]
        machine_name = transition_name[4]

        if transition_type == 'launching':
            launch_index = transition_index
            end_index = -1
        
        else:
            launch_index = -1
            end_index = transition_index

        
        
    
    else: 
        relevant_transition = False
        job_name = ""
        process_name = ""
        machine_name = ""
        launch_index = -1
        end_index = -1
    
    return relevant_transition, job_name, process_name, machine_name, launch_index, end_index
    

