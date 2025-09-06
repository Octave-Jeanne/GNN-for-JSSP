def get_machines_details_from_order_dictionnary(order):
    """
    Returns the description of the machine available in the shop based on "order".
    "order" must be a dictionnary. (See the yaml config file for its format)
    """
    machines_details = []

    for machine_name in order['machines'].keys():
        machine_number = order['machines'][machine_name]
        machines_details.append([machine_name, machine_number])
    return machines_details