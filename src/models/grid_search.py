from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV
import joblib 
from pathlib import Path
import pandas as pd 
import yaml

def grid_search(processed_dir: str,
                param_grid: dict, 
                random_state: int = 42,
                cv: int =5,
                scoring: str = "r2",
                n_jobs: int = -1
                ):
    
    processed_dir = Path(processed_dir)
    X_train = pd.read_csv(processed_dir / "X_train_scaled.csv")
    y_train = pd.read_csv(processed_dir / "y_train.csv")

    grid = GridSearchCV(
        estimator=GradientBoostingRegressor(random_state=random_state),
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs
    )


    grid.fit(X_train, y_train.squeeze())

    #best_model = grid.best_estimator_

    joblib.dump(grid.best_params_, "models/best_params.pkl")




if __name__ == "__main__":

    with open("params.yaml", "r") as f:
        param_grid = yaml.safe_load(f)
    
    if not param_grid:
        raise yaml.YAMLError(f"Error loading YAML file: {param_grid}")
    
    param_grid = param_grid['grid_search']
    processed_dir = Path("data/processed_data")
    grid_search(processed_dir=processed_dir,
                param_grid=param_grid
                )
    