import os
import polars as pl
import polars_ta.talib as pl_ta

def calculate_indicators_for_symbol(df_symbol: pl.DataFrame) -> pl.DataFrame:
    expressions = []

    expressions.extend([
        pl_ta.RSI(pl.col("close_price"), timeperiod=14).alias("RSI"),
        pl_ta.SMA(pl.col("close_price"), timeperiod=20).alias("SMA_Short"),
        pl_ta.SMA(pl.col("close_price"), timeperiod=50).alias("SMA_Long")
    ])

    expressions.extend([
        pl_ta.SMA(pl.col('trading_volume'), timeperiod=20).alias("Vol_SMA")
    ])

    expressions.extend([
        pl.col("high_price").cast(pl.Float64).shift(1).rolling_max(window_size=20).alias("Range_high_price"),
        pl.col("low_price").cast(pl.Float64).shift(1).rolling_min(window_size=20).alias("Range_low_price")
    ])
    
    expressions.extend([
        pl_ta.ADX(pl.col("high_price"), pl.col("low_price"), pl.col("close_price"), timeperiod=14).alias("ADX")
    ])

    return df_symbol.with_columns(expressions)