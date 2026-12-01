import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler 

def normalize_data(path_to_processed_data_dir: str):

    path_to_data = Path(path_to_processed_data_dir)
    if not path_to_data.is_dir():
        raise NotADirectoryError(f"Directory {path_to_data} does not exist")
    
    
    train_path = path_to_data / "X_train.csv"
    test_path = path_to_data / "X_test.csv" 

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    train = train.drop(columns=["date"])
    test = test.drop(columns=["date"])

    scaler = StandardScaler().fit(train)
    train_scale = scaler.transform(train)
    test_scaler = scaler.transform(test)

    train_df = pd.DataFrame(train_scale, columns=train.columns)
    test_df = pd.DataFrame(test_scaler, columns=test.columns)
    train_scaled_path = path_to_data / "X_train_scaled.csv"
    test_scaled_path = path_to_data / "X_test_scaled.csv"
    train_df.to_csv(train_scaled_path, index=False)
    test_df.to_csv(test_scaled_path, index=False)




if __name__ == "__main__":

    path_to_processed_data_dir = "data/processed_data"
    normalize_data(path_to_processed_data_dir)

