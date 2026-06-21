import pandas as pd
import duckdb

def load(df):
    # DuckDB'ye bağlan (dosya tabanlı)
    conn = duckdb.connect('/workspaces/data_product/db/finance.duckdb')
    
    df = df.reset_index()
    
    conn.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    
    conn.register('df_temp', df)
    conn.execute("CREATE OR REPLACE TABLE bronze.yahoo_daily AS SELECT * FROM df_temp")
    
    print("Veri başarıyla DuckDB'de bronze.yahoo_daily tablosuna yazıldı!")
    
    conn.close()