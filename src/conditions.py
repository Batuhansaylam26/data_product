import polars as pl

def calculate_conditions_for_symbol(df_symbol: pl.DataFrame) -> pl.DataFrame:

    expressions = []


    expressions.extend([
        (pl.col("low_price") > pl.col("high_price").shift(1)).alias("gap_up"),
        (pl.col("high_price") < pl.col("low_price").shift(1)).alias("gap_down")
    ])

    expressions.extend([
        (pl.col("open_price") > pl.col("close_price").shift(1)).alias("exhaustion_gap_up"),
        (pl.col("open_price") < pl.col("close_price").shift(1)).alias("exhaustion_gap_down")
    ])


    expressions.extend([
        (pl.col("trading_volume") > (1.5 * pl.col("Vol_SMA"))).alias("high_vol"),
        (pl.col("trading_volume") > (2.0 * pl.col("Vol_SMA"))).alias("extreme_vol")
    ])

    expressions.extend([
        (pl.col("low_price") > pl.col("Range_high_price")).alias("breakout_up"),
        (pl.col("high_price") < pl.col("Range_low_price")).alias("breakout_down")
    ])

    expressions.extend([
        (pl.col("ADX") < 25).alias("consolidation")
    ])


    expressions.extend([
        (pl.col("SMA_Short") > pl.col("SMA_Long")).alias("uptrend"),
        (pl.col("SMA_Short") < pl.col("SMA_Long")).alias("downtrend")
    ])

    expressions.extend([
        (pl.col("RSI") > 70).alias("overbought"),
        (pl.col("RSI") < 30).alias("oversold")
    ])

    return df_symbol.with_columns(expressions)


