import sys
import polars as pl
sys.path.insert(0, '/workspaces/data_product')
from src.indicators import calculate_indicators_for_symbol
def model(dbt, session):
    dbt.config(
        materialized="table",
        schema = "silver"
    )




    lazy_frame_source = dbt.ref("read_bronze").pl().lazy()

    lazy_frame_source = lazy_frame_source.with_columns([
        pl.col("high_price").cast(pl.Float64),
        pl.col("low_price").cast(pl.Float64),
        pl.col("close_price").cast(pl.Float64),
        pl.col("trading_volume").cast(pl.Float64)
    ])

    df_calculated = lazy_frame_source.group_by("ticker_symbol", maintain_order=True).map_groups(
        calculate_indicators_for_symbol,
        schema =None
    ).collect(engine="streaming")
    return df_calculated.to_pandas()