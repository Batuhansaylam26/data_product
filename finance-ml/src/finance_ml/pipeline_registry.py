from typing import Dict
from kedro.pipeline import Pipeline, pipeline
from .pipelines import data_processing as dp
from .pipelines import data_science as ds

def register_pipelines() -> Dict[str, Pipeline]:
    dp_pipe = dp.create_pipeline()
    ds_pipe = ds.create_pipeline()

    return {
        "__default__": dp_pipe + ds_pipe,  # kedro run dediğinde hepsi çalışır
        "data_processing": dp_pipe,        # Sadece bu çalışır
        "data_science": ds_pipe            # Sadece bu çalışır
    }