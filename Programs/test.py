from Programs.Test.test import test

if __name__ == "__main__":

    # Put the path to the chosen config files here
    simulation_run_config_path = r"C:\Users\octav\Documents\Cours\ARIA\IA et ML pour graphes\Projet\Machine scheduling\Programs_v8\Configs\Simulation_configs\testing_existing_model_simulation_config.yaml"
    report_folder_path = r"C:\Users\octav\Documents\Cours\ARIA\IA et ML pour graphes\Projet\Machine scheduling\Programs_v8\Reports\Policy_fit"
    test(simulation_run_config_path = simulation_run_config_path,
         report_folder_path = report_folder_path)