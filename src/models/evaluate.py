
from sklearn.metrics import r2_score, mean_squared_error
import pandas as pd 
import json
import joblib 
from pathlib import Path


def evaluate(processed_dir: str, 
             models_dir: str, 
             metrics_dir: str,
             raw_data:str):
    
    
    # Load the model/params/data 
    raw_data = Path(raw_data)
    processed_dir = Path(processed_dir)
    models_dir = Path(models_dir)
    metrics_dir = Path(metrics_dir)
    params_path = models_dir / "best_params.pkl"
    model_path = models_dir / "gbr_model.pkl"

    X_test = pd.read_csv(processed_dir / "X_test_scaled.csv")
    y_test = pd.read_csv(processed_dir / "y_test.csv")

    if not params_path.exists():
        raise FileNotFoundError(f"params file {params_path} does not exist. run grid_search.py")
    if not model_path.exists():
        raise FileNotFoundError(f"model file {model_path} does not exist. run training.py")
 
    model = joblib.load(model_path)

    # make predictions/evaluate model
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test.squeeze(), y_pred)
    mse = mean_squared_error(y_test.squeeze(), y_pred)

    # save predictions/metrics
    with open(metrics_dir / "scores.json", "w") as f:
        json.dump({"r2": r2, "mse": mse}, f, indent=4)

    d_preds = pd.DataFrame({"y_test": y_test.squeeze(), "y_pred": y_pred})
    d_preds.to_csv(raw_data / "predictions.csv", index=False)

if __name__=="__main__":

    processed_dir = "data/processed_data"
    models_dir = "models"
    metrics_dir = "metrics"
    raw_data = "data"
    evaluate(processed_dir=processed_dir,
             models_dir=models_dir, 
             metrics_dir=metrics_dir,
             raw_data=raw_data)
    








