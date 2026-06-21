from yahooquery import Ticker
import os


async def extract(tickers:str | list, period:str= 'max', interval:str = '1d'):
    number_workers = os.cpu_count()

    t = Ticker(tickers, asynchronous=True, max_workers=number_workers)
    
    # Günlük (1d) ve maksimum geçmişe dönük (max) veriyi çekiyoruz
    df = t.history(period=period, interval=interval)
    return df
