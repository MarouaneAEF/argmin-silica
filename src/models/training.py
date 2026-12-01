import pandas as pd 
from pathlib import Path
import joblib
from sklearn.ensemble import GradientBoostingRegressor


def train_model(processed_dir: str, models_dir: str):
    # 1. Load data 
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)
    X_train = pd.read_csv(processed_dir / "X_train_scaled.csv")
    y_train = pd.read_csv(processed_dir / "y_train.csv")
    # 2. Load best parameters 
    param_path = models_dir / "best_params.pkl"
    if not param_path.exists():
        raise FileNotFoundError(f"best parameters file {param_path} does not existe. Run `grid_search.py`")
    best_params = joblib.load(param_path)
    # 3. Training the model
    gbr = GradientBoostingRegressor(**best_params, random_state=42)
    gbr.fit(X_train, y_train.squeeze())
    # 4. Saving the model 
    joblib.dump(gbr, models_dir / "gbr_model.pkl") 

if __name__ == "__main__":

    train_model("data/processed_data", "models")



