import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml



def split_data(path_to_raw_data_dir: str, path_to_processed_data_dir: str): 
    """ routine pour créer les dataset train et test  à partir de raw data"""

    path_raw_data_file = Path(path_to_raw_data_dir) / "raw.csv"

    if not path_raw_data_file.exists():
        raise FileNotFoundError(f"File {path_raw_data_file} does not exist")

    with open("params.yaml", "r") as f:
        param_split = yaml.safe_load(f)
        
    if not param_split:
        raise yaml.YAMLError(f"Error loading YAML file: {param_split}")   
    
   
    train_size=param_split["data_split"]["train_size"]
    random_state=param_split["data_split"]["random_state"]
    df = pd.read_csv(path_raw_data_file)
    df_feature = df.drop(columns=["silica_concentrate"])
    df_target = df["silica_concentrate"]
    X_train, X_test, y_train, y_test = train_test_split(
                                                        df_feature, 
                                                        df_target, 
                                                        train_size=train_size,
                                                        random_state=random_state
    )
    path_processed_data = Path(path_to_processed_data_dir)
    path_processed_data.mkdir(parents=True, exist_ok=True)

    X_train_path = path_processed_data / "X_train.csv"
    X_test_path = path_processed_data / "X_test.csv"
    y_train_path = path_processed_data / "y_train.csv"
    y_test_path = path_processed_data / "y_test.csv"

    X_train.to_csv(X_train_path, index=False)
    y_train.to_csv(y_train_path, index=False)
    X_test.to_csv(X_test_path, index=False)
    y_test.to_csv(y_test_path, index=False)

if __name__ == "__main__":

    path_to_raw_data_dir = "data/raw_data"
    path_to_processed_data_dir = "data/processed_data"
    split_data(path_to_raw_data_dir, path_to_processed_data_dir)


