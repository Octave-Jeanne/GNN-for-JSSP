from .Basis.Nodes import Place

def process_machines(machines_details):
    """
    Returns all the "machine_waiting" type places in the form of a list of "Place" objects.

    Requirements :
    - "machines_details" must be a list of machine-wise info in the format
        [<machine name (str)> , <machine_number (int)>]
    """

    # Initialize the list of "machine_waiting" type places
    machine_places = []

    # Update the list of "machine_waiting" type places by iterating over
    # the info contained in machines_details
    for machine_details in machines_details:
        machine_name = machine_details[0]
        machine_number = machine_details[1]
        machine_waiting = Place(name = machine_name,
                                initial_token_number = machine_number,  # As many inital token as there is machine of this type in the shop
                                place_type = "machine_waiting")
        machine_places.append(machine_waiting)

    return machine_places