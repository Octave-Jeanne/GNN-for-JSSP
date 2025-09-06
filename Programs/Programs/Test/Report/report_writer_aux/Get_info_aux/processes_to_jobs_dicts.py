def processes_to_jobs_dict(processes):
    job_dict = {}

    for process in processes:
        if process.job_name in job_dict.keys():
            job_dict[process.job_name].append(process.get_process_dict())
        
        else:
            job_dict[process.job_name] =[process.get_process_dict()]
    
    return job_dict
