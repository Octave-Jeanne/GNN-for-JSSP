def process_line(time, processes, line):
    line = line.strip('\n').split(',')

    time += float(line[0])

    for transition_index, transition_fired in enumerate(line[1:]):
        pass
        if int(transition_fired) == 1:
            for process in processes:
                process.update(time, transition_index)
    
    return time, processes

    