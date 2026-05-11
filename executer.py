from data_cleaning import analyse_data
from model_runner import run_baseline_model, run_advanced_model
import pandas as pd

if __name__ == "__main__":
    df = pd.read_csv("footy_data.csv")
    analyse_data(df)
    run_baseline_model(df)
    run_advanced_model(df)