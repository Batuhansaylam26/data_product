from kedro.pipeline import Pipeline, node, pipeline
from .nodes import get_symbols_node, process_data_node, pecnet_preprocess_all_tickers


def create_pipeline(**kwargs) -> Pipeline:
    return pipeline(
        [
            #node(
            #    func=get_symbols_node,
            #    inputs=None,
            #    outputs="bist_symbols",
            #    name="get_symbols_node"
            #),
            node(
                func=process_data_node,
                inputs=["bronze_yahoo_daily", "params:tickers", "params:test_horizon"],
                outputs=["supervised_train_data", "supervised_test_data"],
                name="process_data_node"
            ),
            # node(
            #     func=pecnet_preprocess_all_tickers,
            #     inputs=["bronze_yahoo_daily", "params:tickers",
            #             "params:pecnet_target_col", "params:pecnet_feature_cols",
            #             "params:pecnet_preprocess_params"],
            #     outputs="pecnet_all_data",
            #     name="pecnet_preprocess_all",
            # )
        ]
    )