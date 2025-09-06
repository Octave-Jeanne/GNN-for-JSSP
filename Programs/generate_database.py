from Programs.Database.generate_database import generate_database

if __name__ == "__main__":
    train_folder_path = r"C:\Users\octav\Documents\Cours\ARIA\IA et ML pour graphes\Projet\Machine scheduling\Programs_v4\Database\Train_database"
    train_data_number = 100
    validation_folder_path = r"C:\Users\octav\Documents\Cours\ARIA\IA et ML pour graphes\Projet\Machine scheduling\Programs_v4\Database\Validation_database"
    validation_data_number = 20
    generate_database(train_folder_path, train_data_number, validation_folder_path, validation_data_number)