import sys
sys.path.insert(0, '/workspaces/data_product')
from src.conditions import calculate_conditions_for_symbol
def model(dbt, session):
    dbt.config(
        materialized="table",
        schema = "silver"
    )

    df_source = dbt.ref("set_indicators").pl().lazy()

    df_calculated = df_source.group_by("ticker_symbol", maintain_order=True).map_groups(
        calculate_conditions_for_symbol,
        schema =None
    ).collect(engine="streaming")
    
    return df_calculated