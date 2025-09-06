from .Auxiliary_programs.get_job_details import get_job_details

def get_jobs_details_from_order_dictionnary(order):
    """
    Returns the jobs details of the order.
    (See yaml config file for the order format)
    """
    jobs_details = []
    for job_name in order['jobs'].keys():
        jobs_details.append(get_job_details(job_name, order))
    return jobs_details