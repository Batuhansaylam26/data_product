import asyncio
from extract import extract
from load import load
from argparse import ArgumentParser

parser = ArgumentParser(description="Extract data from yfinance")
parser.add_argument("--tickers", nargs="+", default=["AAPL", "MSFT"], type=list,
                    help="List of tickers")
parser.add_argument("--interval", default="1d", type=str,
                    help="Data interval (e.g., 1d, 1mo, 1y)")
parser.add_argument(
    "--period", default="max", type=str,
                    help="Data period (e.g., 1d, 1mo, 1y)"
)
args = parser.parse_args()
async def main():
    df = await extract(
        tickers=args.tickers,
        period=args.period,
        interval=args.interval
    )
    load(df)

if __name__ == "__main__":
    asyncio.run(main())