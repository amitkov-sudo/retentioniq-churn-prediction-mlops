import os
import argparse
from datetime import datetime

from src.simulate_new_data import simulate_month
from src.training.train_model import main as train_main

def main(execution_date: str):
    month_path = simulate_month(execution_date)
    os.environ["RUN_DATE"] = execution_date
    train_main()

    print(f"Pipeline complete. Month file created: {month_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=datetime.today().strftime("%Y-%m-%d"))
    args = parser.parse_args()
    main(args.date)