
from statsforecast.models import (
    AutoARIMA,
    AutoCES,
    AutoETS,
    AutoMFLES,
    AutoRegressive,
    AutoTBATS,
    AutoTheta,
)
from statsforecast.utils import ConformalIntervals

def build_statsforecast_models(seasonal_length: int, horizon :int, conformal_n_windows: int, models_config: list):
    horizon = horizon
    n_windows = conformal_n_windows



    def prediction_intervals():
        return ConformalIntervals(
            h=horizon,
            n_windows=n_windows,
        )

    def create_model(model_class, alias, defaults, kwargs):
        model_kwargs = {
            **defaults,
            **kwargs,  # YAML değerleri default değerleri ezer
            "alias": alias,
        }
        return model_class(**model_kwargs)

    registry = {
        "AutoARIMA": lambda alias, kwargs: create_model(
            AutoARIMA,
            alias,
            {
                "season_length": seasonal_length,
                "prediction_intervals": prediction_intervals(),
            },
            kwargs,
        ),
        "AutoCES": lambda alias, kwargs: create_model(
            AutoCES,
            alias,
            {
                "season_length": seasonal_length,
                "prediction_intervals": prediction_intervals(),
            },
            kwargs,
        ),
        "AutoETS": lambda alias, kwargs: create_model(
            AutoETS,
            alias,
            {
                "season_length": seasonal_length,
                "prediction_intervals": prediction_intervals(),
            },
            kwargs,
        ),
        "AutoRegressive": lambda alias, kwargs: create_model(
            AutoRegressive,
            alias,
            {
                "lags": sorted({1, seasonal_length}),
                "prediction_intervals": prediction_intervals(),
            },
            kwargs,
        )
    }

    models = []

    for model_config in models_config:
        class_name = model_config["class_name"]
        alias = model_config.get("alias", class_name)
        kwargs = model_config.get("kwargs") or {}
        models.append(registry[class_name](alias, kwargs))

    return models

