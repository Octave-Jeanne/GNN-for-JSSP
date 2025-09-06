from Programs.Train.train import train

if __name__ == "__main__":
    simulation_run_config_path = r"C:\Users\octav\Documents\Cours\ARIA\IA et ML pour graphes\Projet\Machine scheduling\Programs_v8\Configs\Simulation_configs\train_RL_simulation_config.yaml"
    train_config_path = r"C:\Users\octav\Documents\Cours\ARIA\IA et ML pour graphes\Projet\Machine scheduling\Programs_v8\Configs\Train\RL_train.yaml"
    logger_config_path = r"C:\Users\octav\Documents\Cours\ARIA\IA et ML pour graphes\Projet\Machine scheduling\Programs_v8\Configs\logger\logger_config.yaml"

    train(simulation_run_config_path, train_config_path, logger_config_path)