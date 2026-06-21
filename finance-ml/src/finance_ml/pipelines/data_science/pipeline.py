from kedro.pipeline import Pipeline, node, pipeline
from .nodes import (
    train_and_log_mlforecast_models, 
    train_and_log_statsforecast_models, 
    train_pecnet_all_tickers,
    performans_measurement
)

def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [   
            node(
                func=train_and_log_statsforecast_models,
                inputs=[
                    "supervised_train_data", 
                    "params:validation_horizon", 
                    "params:mlflow",
                    "params:statsforecast",

                ],
                outputs="trained_statsforecast_model",
                name="train_and_log_statsforecast_models"
            ),
            node(
                func=performans_measurement,
                inputs=[
                    "supervised_train_data",
                    "supervised_test_data",
                    "params:test_horizon",
                    "trained_statsforecast_model",
                    "trained_mlforecast_model",
                    "params:metrics_path_list",
                    "params:levels"
                ],
                outputs="eval_outcomes",
                name= "performans_measurement"
            ),
            node(
                func=train_and_log_mlforecast_models,
                inputs=[
                    "supervised_train_data", 
                    "params:validation_horizon", 
                    "params:mlforecast",
                    "params:optuna.n_trials",
                    "params:optuna.study_kwargs",
                    "params:optuna.optimize_kwargs",
                    "params:mlflow",
                ],
                outputs="trained_mlforecast_model",
                name="train_and_log_mlforecast_models"
            ),
            # node(
            #     func=train_pecnet_all_tickers,
            #     inputs=["pecnet_all_data", "params:pecnet_hyperparams", "params:mlflow"],
            #     outputs="pecnet_models",
            #     name="pecnet_train_all",
            # )

            
        ]
    )