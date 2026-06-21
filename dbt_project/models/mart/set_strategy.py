import polars as pl
import sys
sys.path.insert(0, '/workspaces/data_product')
from src.strategy import classify_strategy_for_symbol
def model(dbt, session):
    dbt.config(
        materialized="table",
        schema = "gold"
    )

    df_source = dbt.ref("set_conditions").pl().lazy()
    
    df_calculated = df_source.group_by("ticker_symbol", maintain_order=True).map_groups(
        classify_strategy_for_symbol,
        schema =None
    ).collect(engine="streaming")
    
    return df_calculated

