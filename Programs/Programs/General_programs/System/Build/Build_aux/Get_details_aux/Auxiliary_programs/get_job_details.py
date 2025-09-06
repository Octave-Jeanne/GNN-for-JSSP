def get_job_details(job_name, order):
    """
    Returns the job description 

    Requirements :
    - "job_name" must be a string corresponding to the name of the job
    - "order" must be a dictionnary containing the info of the jobs. (See yaml config file for the format)
    """
    job_detail = [job_name] + [order['jobs'][job_name]['deadline']] + [[] for i in range(len(order['jobs'][job_name].keys()) - 1)]
    for key in order['jobs'][job_name].keys():
        if key != 'deadline':
            process_order = order['jobs'][job_name][key]['order'] - 1
            job_detail[process_order + 2].append(key)
            job_detail[process_order + 2].append(order['jobs'][job_name][key]['machine'])
            job_detail[process_order + 2].append(order['jobs'][job_name][key]['duration'])
    return job_detail