import os
import pandas as pd
import mlflow
import mlforecast.flavor
from mlforecast.auto import AutoMLForecast
from typing import Any, Dict, Optional
import mlflavors
from statsforecast import StatsForecast
from mlforecast.utils import PredictionIntervals

import sys
sys.path.insert(0, "/workspaces/data_product/pecnetframework")
from pecnet.utils import Utility
from pecnet.network import PecnetBuilder
import torch
from .mlforecast_models import (
    my_ridge_model, my_elasticnet_model, 
    my_random_forest_model, my_extra_trees_model,
    my_initial_configs, my_fit_config,
)
from .statsforecast_models import build_statsforecast_models



def train_and_log_mlforecast_models(
    train_data: pd.DataFrame, 
    validation_horizon: int, 
    mlforecast_config: dict,
    n_trials: int,
    study_kwargs: Dict[str, Any], 
    optimize_kwargs: Dict[str, Any], 
    mlflow_config: Dict[str, Any],
) -> AutoMLForecast:
    

    auto_mlf = AutoMLForecast(
        models={
            "Ridge": my_ridge_model,
            "ElasticNet": my_elasticnet_model,
            "RandomForest": my_random_forest_model,
            "ExtraTrees": my_extra_trees_model
        },
        freq=1, 
        init_config=my_initial_configs,
        fit_config=my_fit_config
    )

    n_windows = mlforecast_config['n_windows']

    with mlflow.start_run(run_name= "MlForecast Train", nested= True):
        
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("validation_horizon", validation_horizon)

        print("\nTraining MLForecast models with Optuna hyperparameter tuning...")
        auto_mlf.fit(
            df=train_data,
            id_col="unique_id",
            time_col="ds",
            target_col="y",
            h=validation_horizon,
            study_kwargs=study_kwargs,
            optimize_kwargs=optimize_kwargs,
            n_windows=n_windows,
            num_samples= n_trials,
            prediction_intervals= PredictionIntervals(
                n_windows= n_windows,
                h = validation_horizon
            )
        )

        for model_name, auto_model in auto_mlf.results_.items():
            best_trial = auto_model.best_trial
            config = best_trial.user_attrs.get("config", {})

            mlflow.log_metric(f"{model_name}_best_smape", best_trial.value)
            mlflow.log_param(f"{model_name}_best_trial_number", best_trial.number)
            mlflow.log_dict(config, artifact_file=f"best_configs/{model_name}_best_config.json")

            for section_name, section_params in config.items():
                if section_params is None:
                    continue
                for param_name, param_value in section_params.items():
                    mlflow.log_param(f"{model_name}_{section_name}_{param_name}", str(param_value))
                    
        for model_name, model in auto_mlf.models_.items():
            mlforecast.flavor.log_model(model, artifact_path=None, name=model_name)
            
    return auto_mlf







def train_and_log_statsforecast_models(
    train_data,
    validation_horizon: int,
    mlflow_config: Dict[str, Any],
    statsforecast_config: Dict,
) -> StatsForecast:
    print(
        'Statsforecast configuration is starting...'
    )

    freq = statsforecast_config['freq']
    n_windows = statsforecast_config['conformal_n_windows']

    models_config = statsforecast_config['models']

    print(
        'Statsforecast configuration is done.'
    )
 

    sl = train_data.attrs["metadata"]["seasonal_length"]

    print(
        'Reading data is done.'
    )
 
    print(
        'Models are building...'
    )
 

    models = build_statsforecast_models(
        seasonal_length=sl,
        horizon=validation_horizon,
        conformal_n_windows=n_windows,
        models_config= models_config
    )

    with mlflow.start_run(
        run_name="StatsForecast Training",
        nested= True
    ) as run:

        mlflow.log_param("validation_horizon", validation_horizon)
        mlflow.log_param("n_windows", n_windows)
        mlflow.log_param("freq", str(freq))

        mlflow_dataset = mlflow.data.from_pandas(
            train_data,
            name="train_data",
        )

        mlflow.log_input(
            dataset=mlflow_dataset,
            context="training",
        )

        
        print(
            'Statsforecast training is starting ...'
        )

        sf = StatsForecast(
            models=models,
            freq=freq,
            n_jobs=-1,
            verbose=True
        )

        print(
            'Statsforecast instance is created.'
        )

        fitted_models = sf.fit(
            df = train_data
        )
        print(
            'Statsforecast training is done.'
        )
        log_model_kwargs = {
            "statsforecast_model": fitted_models,
            "artifact_path": None,
            "serialization_format": "pickle",
        }

        mlflavors.statsforecast.log_model(**log_model_kwargs)


    return sf

from .utils import get_metrics, evaluate, get_prediction, set_sf_plot, set_forecast_plots

def performans_measurement(
        train_dataset: pd.DataFrame,
        test_dataset:pd.DataFrame, 
        test_horizon: int, 
        statsforecast_model: StatsForecast, 
        mlflorecast_model:mlforecast.MLForecast, 
        metrics_path: list,
        level: list = None,
    ):
    
    pred_df = get_prediction(
        test_dataset,
        test_horizon,
        statsforecast_model,
        mlflorecast_model,
        level
    )
    
    metrics = get_metrics(
        metrics_path
    )

    eval_outcomes = evaluate(
        pred_df,
        metrics
    )

    set_forecast_plots(
        train_df=train_dataset,
        pred_df=pred_df,
        levels=level
    )

    return eval_outcomes




 


def train_pecnet_all_tickers(
    pecnet_data: dict,
    hyperparams: dict,
    mlflow_config: dict,
) -> dict:

    models = {}
    for ticker, data in pecnet_data.items():
        X_train_t = data["target"]["X_train"]
        X_test_t = data["target"]["X_test"]
        y_train = data["y_train"]
        y_test = data["y_test"]
        target_series = data["target_series"]
        feature_X_trains = data["feature_X_trains"]
        feature_X_tests = data["feature_X_tests"]

        # MLflow ayarları
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name=mlflow_config["experiment_name"])

        with mlflow.start_run(run_name=f"{mlflow_config.get('run_name','PecNet')}_{ticker}", nested=True):
            mlflow.log_params(hyperparams)
            mlflow.log_param("ticker", ticker)

            Utility.set_seed(hyperparams.get("seed", 42))
            Utility.set_hyperparameters(
                learning_rate=hyperparams["learning_rate"],
                epoch_size=hyperparams["epoch_size"],
                batch_size=hyperparams["batch_size"],
                hidden_units_sizes=hyperparams["hidden_units_sizes"],
            )

            builder = PecnetBuilder()
            builder.add_variable_network(X_train_t, y_train)

            # Destek ağları
            for i, X_tr in enumerate(feature_X_trains):
                target_ref = builder.pecnet.get_target_values_for_current_variable_network()
                builder.add_variable_network(X_tr, target_ref)

            pecnet = builder.add_error_network().add_final_network().build()

            # Tahmin için test girdilerini sırayla birleştir
            test_inputs = [X_test_t] + feature_X_tests
            preds = pecnet.predict(*test_inputs, test_target=y_test)

            result = pecnet.evaluate(preds, target_series)
            for k, v in result.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, v)

            # Model kaydı
            model_path = f"/workspaces/data_product/finance-ml/data/06_models/pecnet_{ticker}.pt"
            torch.save(pecnet, model_path) 
            mlflow.log_artifact(model_path,artifact_path=None, name=f"pecnet_model_{ticker}")

            mlflow.log_metric("tomorrow_prediction", float(preds[-1]))
            models[ticker] = pecnet

    return models
