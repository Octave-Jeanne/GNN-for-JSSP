class Process():
    """
    Auxiliary object used to post-process the report file 
    """

    def __init__(self, job_name, process_name, machine_name, launch_index = -1, end_index = -1):
        """
        Store the process informations that could be extracted from the transition name used to create this object
        """

        self.job_name = job_name
        self.process_name = process_name
        self.machine_name = machine_name
        self.launch_index = launch_index
        self.end_index = end_index

    def assign_launch_index(self, launch_index):
        """
        Update the launch index if it is found in an other transition name
        """
        self.launch_index = launch_index

    def assign_end_index(self, end_index):
        """
        Update the end index if it is found in an other transition name
        """
        self.end_index = end_index


    def update(self, time, index):
        """
        Assign new info on the process based on the time and the index of the transition that was fired.
        """

        # If the transition that was fired corresponds to the launching of the process then the process starts at
        # the time given as argument.
        if index == self.launch_index:
            self.start_time = time

        # If the transition that was fired corresponds to the end of the process then the duration of the process can be computed
        # using the time given as argument and the existing process info.
        elif index == self.end_index:
            self.duration = time - self.start_time
        
        pass
    
    def get_process_dict(self):
        """
        Returns a dictionnary compatible with the plot_gantt function.
        """
        
        return {"machine" : self.machine_name,
                "start" : self.start_time,
                "duration" : self.duration}