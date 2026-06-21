from .utils import get_bist_symbols, preprocess, build_supervised_data

from scipy.signal import detrend, find_peaks
from statsmodels.tsa.stattools import acf

import sys
sys.path.insert(0, "/workspaces/data_product/pecnetframework")
from pecnet.preprocessing import DataPreprocessor
import pandas as pd
import numpy as np


def get_symbols_node():
    return get_bist_symbols()

def process_data_node(raw_data, tickers, test_horizon):
    preprocessed = preprocess(raw_data, tickers)
    train_df, test_df = build_supervised_data(preprocessed, tickers, test_horizon)
    return train_df, test_df




def pecnet_preprocess_all_tickers(
    bronze_data: pd.DataFrame,
    tickers: list,
    target_col: str,
    feature_cols: list,
    preprocess_params: dict,
) -> dict:
    all_data = {}
    dp = DataPreprocessor()

    for ticker in tickers:
        stock_df = bronze_data[bronze_data["unique_id"] == ticker].copy()
        stock_df.sort_values("Date", inplace=True)

        target_series = stock_df[target_col].values.astype(float)
        timestamps = stock_df["Date"].values

        # Hedef seri
        X_train_t, X_test_t, y_train, y_test = dp.preprocess(
            data=target_series, **preprocess_params
        )

        # Destek serileri
        feature_X_trains = []
        feature_X_tests = []
        feature_names = []
        for col in feature_cols:
            if col not in stock_df.columns:
                continue
            series = stock_df[col].values.astype(float)
            series = series[~np.isnan(series)]
            X_tr, X_te, _, _ = dp.preprocess(data=series, **preprocess_params)
            feature_X_trains.append(X_tr)
            feature_X_tests.append(X_te)
            feature_names.append(col)

        all_data[ticker] = {
            "target": {"X_train": X_train_t, "X_test": X_test_t},
            "y_train": y_train,
            "y_test": y_test,
            "timestamps": timestamps,
            "target_series": target_series,
            "feature_X_trains": feature_X_trains,
            "feature_X_tests": feature_X_tests,
            "feature_names": feature_names,
        }
    return all_data


