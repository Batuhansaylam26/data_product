

import optuna
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from mlforecast.auto import AutoModel


def my_ridge_config(trial: optuna.Trial) -> dict:
    alpha = trial.suggest_float("alpha", 0.01, 10.0, log=True)
    return {"alpha": alpha}

def my_elasticnet_config(trial: optuna.Trial) -> dict:
    alpha = trial.suggest_float("alpha", 0.01, 10.0, log=True)
    l1_ratio = trial.suggest_float("l1_ratio", 0.05, 0.95)
    return {
        "alpha": alpha, "l1_ratio": l1_ratio, 
        "max_iter": 10000, "random_state": 26
    }

def my_random_forest_config(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "max_depth": trial.suggest_int("max_depth", 2, 24),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 25),
        "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        "random_state": 26, "n_jobs": -1,
    }

def my_extra_trees_config(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "max_depth": trial.suggest_int("max_depth", 2, 24),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 25),
        "max_features": trial.suggest_float("max_features", 0.5, 1.0),
        "random_state": 26, "n_jobs": -1,
    }

def my_initial_configs(trial: optuna.Trial) -> dict:
    lags_name = trial.suggest_categorical("lags", ["1", "1_7", "1_7_20", "1_7_20_60"])
    lags_map = {
        "1": [1], "1_7": [1, 7], 
        "1_7_20": [1, 7, 20], "1_7_20_60": [1, 7, 20, 60]
    }
    return {"lags": lags_map[lags_name]}

def my_fit_config(trial: optuna.Trial) -> dict:
    return {'static_features': []}

my_ridge_model = AutoModel(model=Ridge(), config=my_ridge_config)
my_elasticnet_model = AutoModel(model=ElasticNet(), config=my_elasticnet_config)
my_random_forest_model = AutoModel(model=RandomForestRegressor(), config=my_random_forest_config)
my_extra_trees_model = AutoModel(model=ExtraTreesRegressor(), config=my_extra_trees_config)




