import requests
import pandas as pd
import numpy as np
from coreforecast.differences import num_diffs, diff
from coreforecast.seasonal import find_season_length
def get_bist_symbols():
    url = "https://scanner.tradingview.com/turkey/scan"
    payload = {
        "columns": ["name"],
        "filter": [{"left": "exchange", "operation": "equal", "right": "BIST"},
                   {"left": "type", "operation": "equal", "right": "stock"}],
        "range": [0, 1000]
    }
    response = requests.post(url, json=payload)
    data = response.json()
    return [item["d"][0] for item in data["data"]]

def preprocess(data: pd.DataFrame, tickers: list) -> pd.DataFrame:
    new_data = []
    data['Date'] = pd.to_datetime(data['Date']).reset_index(drop=True)

    data["ds"] = data.groupby("unique_id").cumcount().astype(int)
    for ticker in tickers:


        ticker_df = data[data["unique_id"] == ticker].copy()

        ticker_df.sort_values("Date", inplace=True)
        ticker_df.drop_duplicates("Date", inplace=True)
        #ticker_df.dropna(subset=["y"], inplace=True)
        ticker_df[[
            "Open",
            "High",
            "Low",
            "Volume",
            "previous"
        ]] = ticker_df[[    
            "Open",
            "High",
            "Low",
            "Volume",
            "y"
        ]].shift(1)

        ticker_df.dropna(inplace=True)
        ticker_df.reset_index(drop=True, inplace=True)
        ticker_df.drop(["Date"], axis=1, inplace=True)
        print(f"Preprocessed {ticker}: {len(ticker_df)} rows")
        print(
            f"Columns: {ticker_df.columns.tolist()} | "
            f"Date range: {ticker_df['ds'].min()} to {ticker_df['ds'].max()}"
            f" | Missing values: {ticker_df.isnull().sum().to_dict()}"
        )
        new_data.append(ticker_df)

    return pd.concat(new_data, ignore_index=True, sort=False)

        
def find_seasonal_length_per_ticker(data: pd.DataFrame, n_diffs: int):
    data_copy = data.copy()
    if n_diffs > 0:
        for i in range(1,n_diffs):
            data_copy['y'] = diff( data_copy['y'], 1)
            data_copy.dropna(
                axis=0,
                inplace=True
            )
    sl = find_season_length(data_copy['y'].values ,365)
    return sl



def build_supervised_data(
    df: pd.DataFrame,
    tickers: list,
    test_horizon: int = 30,
):
    print("\n[2/9] Building supervised data: y_t=Close_t, X_t=OHLCV_(t-1)...")

    train_val_data = []
    test_data = []

    temp_n_diff = 0
    temp_sl = 0
    for ticker in tickers:
        filtered_data = df[df["unique_id"] == ticker].copy()

        n = len(filtered_data)
        train_val_end = n -  test_horizon


        filtered_train_data = filtered_data.iloc[:train_val_end]
        filtered_test_data = filtered_data.iloc[train_val_end:]


        train_val_data.append(filtered_train_data)
        test_data.append(filtered_test_data)

        ticker_n_diffs = num_diffs(filtered_train_data['y'].values,5)
        if ticker_n_diffs >= temp_n_diff:
            n_diffs = ticker_n_diffs

        ticker_seasonal_length = find_seasonal_length_per_ticker(filtered_train_data, n_diffs=n_diffs)
        if ticker_seasonal_length >= temp_sl:
            seasonal_length = ticker_seasonal_length

    metadata = {
        'num_diffs' : n_diffs,
        'seasonal_length' : seasonal_length
    }






    supervised_train_df = pd.concat(train_val_data, ignore_index=True, sort=False)
    supervised_train_df.attrs["metadata"] = metadata

    supervised_test_df = pd.concat(test_data, ignore_index=True, sort=False)
    supervised_test_df.attrs["metadata"] = metadata

    

    supervised_train_df.to_parquet('/workspaces/data_product/finance-ml/data/05_model_input/supervised_train.parquet', index=False)
    supervised_test_df.to_parquet('/workspaces/data_product/finance-ml/data/05_model_input/supervised_test.parquet', index=False)
    return supervised_train_df, supervised_test_df

