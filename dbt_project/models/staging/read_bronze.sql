WITH bronze_data AS (
    SELECT * FROM {{ source('bronze_source', 'yahoo_daily') }}
)

SELECT
    UPPER(symbol) AS ticker_symbol,
    CAST(date AS DATE) AS price_date,
    CAST(open AS NUMERIC(18, 4)) AS open_price,
    CAST(high AS NUMERIC(18, 4)) AS high_price,
    CAST(low AS NUMERIC(18, 4)) AS low_price,
    CAST(close AS NUMERIC(18, 4)) AS close_price,
    CAST(volume AS BIGINT) AS trading_volume
FROM bronze_data