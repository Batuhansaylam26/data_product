import polars as pl

def classify_strategy_for_symbol(df_symbol: pl.DataFrame) -> pl.DataFrame:
    cols = df_symbol.columns
    
    required_cols = ["gap_up", "gap_down", "breakout_up", "breakout_down", "high_vol", "extreme_vol", "consolidation", "uptrend", "downtrend", "overbought", "oversold"]
    if not all(c in cols for c in required_cols):
        return df_symbol  
    
    
    df_calculated = df_symbol.with_columns(
        pl.when(
            # 1. Breakaway Up: Direnç kırılımı + Yüksek Hacim + Bir önceki bar yatayda
            pl.col("gap_up") & pl.col("breakout_up") & pl.col("high_vol") & pl.col("consolidation").shift(1)
        ).then(pl.lit("Breakaway Up"))
        
        .when(
            # 2. Breakaway Down: Destek kırılımı + Yüksek Hacim + Bir önceki bar yatayda
            pl.col("gap_down") & pl.col("breakout_down") & pl.col("high_vol") & pl.col("consolidation").shift(1)
        ).then(pl.lit("Breakaway Down"))
        
        .when(
            # 3. Exhaustion Up: Trend içi aşırı alım + Ekstrem Hacim + Yatay piyasa değil
            pl.col("exhaustion_gap_up") & pl.col("uptrend") & pl.col("overbought") & pl.col("extreme_vol") & ~pl.col("consolidation")
        ).then(pl.lit("Exhaustion Up"))
        
        .when(
            # 4. Exhaustion Down: Trend içi aşırı satım + Ekstrem Hacim + Yatay piyasa değil
            pl.col("exhaustion_gap_down") & pl.col("downtrend") & pl.col("oversold") & pl.col("extreme_vol") & ~pl.col("consolidation")
        ).then(pl.lit("Exhaustion Down"))
        
        .when(
            # 5. Runaway Up: Trend içi gap + Kırılım yok + Aşırı alım değil + Yatay değil
            pl.col("gap_up") & pl.col("uptrend") & ~pl.col("breakout_up") & ~pl.col("overbought") & ~pl.col("consolidation")
        ).then(pl.lit("Runaway Up"))
        
        .when(
            # 6. Runaway Down: Trend içi gap + Kırılım yok + Aşırı satım değil + Yatay değil
            pl.col("gap_down") & pl.col("downtrend") & ~pl.col("breakout_down") & ~pl.col("oversold") & ~pl.col("consolidation")
        ).then(pl.lit("Runaway Down"))
        
        .when(
            # 7. Common Up: Kırılım yok + Düşük hacim
            pl.col("gap_up") & ~pl.col("breakout_up") & ~pl.col("high_vol")
        ).then(pl.lit("Common Up"))
        
        .when(
            # 8. Common Down: Kırılım yok + Düşük hacim
            pl.col("gap_down") & ~pl.col("breakout_down") & ~pl.col("high_vol")
        ).then(pl.lit("Common Down"))
        
        # Hiçbir şarta uymuyorsa 'None' basıyoruz (np.select'teki default değeri)
        .otherwise(pl.lit("None"))
        .alias("Gap_Type")
    )

    return df_calculated

