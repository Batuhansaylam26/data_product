import pandas as pd 
import statsforecast
from statsforecast import StatsForecast
import mlforecast
from typing import List, Callable
from importlib import import_module
import matplotlib.pyplot as plt
import mlflow
import re


def align_prediction_dates(
    prediction_df: pd.DataFrame,
    expected_dates: pd.DataFrame
) -> pd.DataFrame:

    if hasattr(prediction_df, "to_pandas"):
        prediction_df = prediction_df.to_pandas()

    if "unique_id" not in prediction_df.columns:
        prediction_df = prediction_df.reset_index()

    prediction_df = (
        prediction_df
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )

    prediction_df["_forecast_step"] = (
        prediction_df.groupby(
            "unique_id",
            observed=True,
        ).cumcount()
    )

    date_mapping = expected_dates.copy()

    date_mapping["_forecast_step"] = (
        date_mapping.groupby(
            "unique_id",
            observed=True,
        ).cumcount()
    )

    return (
        prediction_df
        .drop(columns=["ds"])
        .merge(
            date_mapping,
            on=["unique_id", "_forecast_step"],
            how="left",
            validate="one_to_one",
        )
        .drop(columns=["_forecast_step"])
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )


def get_prediction(
    test_dataset: pd.DataFrame,
    test_horizon: int,
    statsforecast_model: statsforecast.StatsForecast,
    mlforecast_model: mlforecast.MLForecast,
    level: list | None = None
) -> pd.DataFrame:

    X_test = (
        test_dataset
        .drop(columns=["y"])
        .sort_values(["unique_id", "ds"])
        .reset_index(drop=True)
    )

    expected_dates = (
        test_dataset[["unique_id", "ds"]]
        .sort_values(["unique_id", "ds"])
        .drop_duplicates(
            subset=["unique_id", "ds"],
            keep="last",
        )
        .reset_index(drop=True)
    )

    horizon_counts = expected_dates.groupby(
        "unique_id",
        observed=True,
    ).size()

    if not horizon_counts.eq(test_horizon).all():
        raise ValueError(
            "Her ticker test_horizon kadar satıra sahip olmalı. "
            f"Bulunan: {horizon_counts.to_dict()}"
        )

    
    pred_df_sf = statsforecast_model.predict(
        h=test_horizon,
        X_df=X_test,
        level=level,
    )

    pred_df = align_prediction_dates(pred_df_sf, expected_dates)

    pred_df_mlf = mlforecast_model.predict(
        h=test_horizon,
        X_df=X_test,
        level=level,
    )

    pred_df_mlf = align_prediction_dates(
        pred_df_mlf,
        expected_dates=expected_dates
    )

    overlapping_columns = (
        set(pred_df.columns)
        & set(pred_df_mlf.columns)
    ) - {"unique_id", "ds"}

    if overlapping_columns:
        raise ValueError(
            "StatsForecast ve MLForecast model isimleri çakışıyor: "
            f"{sorted(overlapping_columns)}"
        )

    pred_df = pred_df.merge(
        pred_df_mlf,
        on=["unique_id", "ds"],
        how="left",
        validate="one_to_one",
    )

    actual_df = (
        test_dataset[
            ["unique_id", "ds", "y"]
        ]
        .sort_values(["unique_id", "ds"])
        .drop_duplicates(
            subset=["unique_id", "ds"],
            keep="last",
        )
    )

    pred_df = pred_df.merge(
        actual_df,
        on=["unique_id", "ds"],
        how="left",
        validate="one_to_one",
    )

    if pred_df["y"].isna().any():
        raise ValueError(
            "Bazı tahmin satırları test datasındaki y değerleriyle eşleşmedi."
        )

    prediction_dataset = mlflow.data.from_pandas(
        pred_df,
        name="prediction_dataset",
        targets="y",
    )

    mlflow.log_input(
        dataset=prediction_dataset,
        context="prediction",
    )

    return pred_df



def get_metrics(metrics_path_list):
    metrics_list =[]
    for metric_path in metrics_path_list:
        module_path, object_name = metric_path.rsplit(".", 1)

        module = import_module(module_path)

        metrics_list.append(
            getattr(module, object_name)
        )

    return metrics_list

    
def evaluate(
    df: pd.DataFrame,
    metrics: List[Callable],
) -> pd.DataFrame:

    models = [
        column
        for column in df.columns
        if column not in {"unique_id", "y", "ds"}
        and "-lo-" not in column
        and "-hi-" not in column
    ]

    evaluations = []
    mlflow_metrics = {}

    for metric in metrics:
        metric_result = metric(
            df=df,
            models=models,
            id_col="unique_id",
            target_col="y",
        )

        metric_name = metric.__name__
        metric_result["metric"] = metric_name
        evaluations.append(metric_result)
        

        for model in models:
            values = pd.to_numeric(
                metric_result[model],
                errors="coerce",
            ).dropna()

            if values.empty:
                continue

            safe_model_name = re.sub(
                r"[^a-zA-Z0-9_.-]+",
                "_",
                model,
            )

            mlflow_metrics[
                f"evaluation.{safe_model_name}.{metric_name}"
            ] = float(values.mean())

    if mlflow_metrics:
        mlflow.log_metrics(mlflow_metrics)

    eval_df = pd.concat(
        evaluations,
        ignore_index=True,
    )

    return eval_df[
        ["unique_id", "metric", *models]
    ]



def set_sf_plot(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> None:



    train_history = train_df[
        ["unique_id", "ds", "y"]
    ].copy()

    test_actuals = (
        pred_df[["unique_id", "ds", "y"]]
        .dropna(subset=["y"])
        .copy()
    )

    # Train ve test gerçeklerini tek actual seri yap.
    history_df = (
        pd.concat(
            [train_history, test_actuals],
            ignore_index=True,
        )
        .sort_values(["unique_id", "ds"])
        .drop_duplicates(
            subset=["unique_id", "ds"],
            keep="last",
        )
    )

    plot_df = (
        pred_df
        .sort_values(["unique_id", "ds"])
        .drop_duplicates(
            subset=["unique_id", "ds"],
            keep="last",
        )
    )

    models = [
        column
        for column in plot_df.columns
        if column not in {"unique_id", "ds", "y"}
        and "-lo-" not in column
        and "-hi-" not in column
    ]

    for model_name in models:
        available_levels = [
            level
            for level in [90, 95]
            if {
                f"{model_name}-lo-{level}",
                f"{model_name}-hi-{level}",
            }.issubset(plot_df.columns)
        ]

        interval_columns = [
            f"{model_name}-{bound}-{level}"
            for level in available_levels
            for bound in ("lo", "hi")
        ]

        model_plot_df = plot_df[
            [
                "unique_id",
                "ds",
                model_name,
                *interval_columns,
            ]
        ].copy()

        fig = StatsForecast.plot(
            history_df,
            model_plot_df,
            level=available_levels or None,
            max_insample_length=120,
            plot_random=False,
            engine="matplotlib",
        )

        safe_model_name = re.sub(
            r"[^a-zA-Z0-9_.-]+",
            "_",
            model_name,
        )

        mlflow.log_figure(
            figure=fig,
            artifact_file=(
                f"plots/forecasts/"
                f"{safe_model_name}_forecast.png"
            ),
        )

        plt.close(fig)



from utilsforecast.plotting import plot_series


def set_forecast_plots(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    levels: list[int] | None = None,
) -> None:

    levels = levels or [90, 95]

    if "y" not in pred_df.columns:
        raise ValueError(
            "pred_df içerisinde test gerçeklerini içeren 'y' kolonu yok."
        )

    train_history = train_df[
        ["unique_id", "ds", "y"]
    ].copy()

    test_actuals = (
        pred_df[["unique_id", "ds", "y"]]
        .dropna(subset=["y"])
        .copy()
    )

    history_df = (
        pd.concat(
            [train_history, test_actuals],
            ignore_index=True,
        )
        .sort_values(["unique_id", "ds"])
        .drop_duplicates(
            subset=["unique_id", "ds"],
            keep="last",
        )
    )

    plot_df = (
        pred_df
        .sort_values(["unique_id", "ds"])
        .drop_duplicates(
            subset=["unique_id", "ds"],
            keep="last",
        )
    )

    # StatsForecast ve MLForecast modellerinin tamamı
    models = [
        column
        for column in plot_df.columns
        if column not in {"unique_id", "ds", "y"}
        and "-lo-" not in column
        and "-hi-" not in column
    ]

    for model_name in models:
        available_levels = [
            level
            for level in levels
            if {
                f"{model_name}-lo-{level}",
                f"{model_name}-hi-{level}",
            }.issubset(plot_df.columns)
        ]

        interval_columns = [
            f"{model_name}-{bound}-{level}"
            for level in available_levels
            for bound in ("lo", "hi")
        ]

        model_plot_df = plot_df[
            [
                "unique_id",
                "ds",
                model_name,
                *interval_columns,
            ]
        ].copy()

        fig = plot_series(
            df=history_df,
            forecasts_df=model_plot_df,
            models=[model_name],
            level=available_levels or None,
            max_insample_length=120,
            plot_random=False,
            engine="matplotlib",
        )

        safe_model_name = re.sub(
            r"[^a-zA-Z0-9_.-]+",
            "_",
            model_name,
        )

        mlflow.log_figure(
            figure=fig,
            artifact_file=(
                f"plots/forecasts/"
                f"{safe_model_name}_forecast.png"
            ),
        )

        plt.close(fig)