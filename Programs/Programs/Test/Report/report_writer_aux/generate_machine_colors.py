def generate_machine_colors(machine_names):
    predefined_colors = ["red", "blue", "green", "orange", "cyan", "purple", "yellow", "pink"]

    machine_colors = {}
    for machine_index, machine_name in enumerate(machine_names):
        machine_colors[machine_name] = predefined_colors[machine_index]
    
    return machine_colors


