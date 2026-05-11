import pandas as pd
from data_cleaning import add_features, clean_data
from model import (
    split_data,
    prepare_features,
    prepare_advanced_features,
    build_and_evaluate_model,
)


def run_baseline_model(df):
    df = clean_data(df)
    training_df, validation_df = split_data(df)
    data = prepare_features(training_df, validation_df)
    
    print("=== Baseline model ===")
    build_and_evaluate_model(training_df, validation_df, data)


def run_advanced_model(df):
    df = clean_data(df)
    df = add_features(df)
    training_df, validation_df = split_data(df)
    data = prepare_advanced_features(training_df, validation_df)
    rolling_cols = [
        "home_team_avg_xg_last5", "away_team_avg_xg_last5",
        "home_team_avg_goals_for_last5", "away_team_avg_goals_for_last5",
    ]
    print("TRAIN rolling stats:")
    print(data["X_train"][rolling_cols].describe())
    print("VALID rolling stats:")
    print(data["X_valid"][rolling_cols].describe())
    print("=== Advanced model ===")
    build_and_evaluate_model(training_df, validation_df, data)




