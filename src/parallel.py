"""import os
import polars as pl
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

def run_multicore_pipeline(df_source, symbol_col: str, target_function) -> pl.DataFrame:
    symbol_groups = df_source.partition_by(symbol_col, maintain_order=True)
    cpu_count = os.cpu_count()
    
    total_symbols = len(symbol_groups)

    num_workers = min(cpu_count, total_symbols)
    print(f"\n[INFO] {total_symbols} farklı sembol {num_workers} çekirdek ile işlenmeye başlıyor...")

    results = []
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        chunks = executor.map(target_function, symbol_groups, chunksize=max(1, total_symbols // (num_workers * 2)))
        
        for result_df in tqdm(chunks, total=total_symbols, desc="Symbols Processing", leave=True):
            results.append(result_df)

    return pl.concat(results)"""