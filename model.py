import pandas as pd
import numpy as np
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def split_data(df):
    training_seasons = [
        '2018/2019', '2019/2020', '2020/2021', '2021/2022',
        '2022/2023', '2023/2024', '2024/2025',
    ]
    training_data = df[df['season'].isin(training_seasons)]
    validation_data = df[df['season'] == '2025/2026']
    return training_data, validation_data


BASE_FEATURES = [
    "home_team", "away_team", "league_name",
    "game_week", "is_neutral_venue", "is_crowds",
]
BASE_NUMERIC = ["game_week", "is_neutral_venue", "is_crowds"]

# Advanced = baseline + PRE-MATCH rolling form (no leakage).
ADVANCED_FEATURES = BASE_FEATURES + [
    "home_team_avg_xg_last5",
    "away_team_avg_xg_last5",
    "home_team_avg_goals_for_last5",
    "home_team_avg_goals_against_last5",
    "away_team_avg_goals_for_last5",
    "away_team_avg_goals_against_last5",
]
ADVANCED_NUMERIC = BASE_NUMERIC + [
    "home_team_avg_xg_last5",
    "away_team_avg_xg_last5",
    "home_team_avg_goals_for_last5",
    "home_team_avg_goals_against_last5",
    "away_team_avg_goals_for_last5",
    "away_team_avg_goals_against_last5",
]

CATEGORICAL_FEATURES = ["league_name", "home_team", "away_team"]


def _prepare(training_data, validation_data, features, numeric_features):
    return {
        "X_train": training_data[features],
        "X_valid": validation_data[features],
        "y_train_home": training_data["home_goals"],
        "y_valid_home": validation_data["home_goals"],
        "y_train_away": training_data["away_goals"],
        "y_valid_away": validation_data["away_goals"],
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": numeric_features,
    }


def prepare_features(training_data, validation_data):
    return _prepare(training_data, validation_data, BASE_FEATURES, BASE_NUMERIC)


def prepare_advanced_features(training_data, validation_data):
    return _prepare(training_data, validation_data, ADVANCED_FEATURES, ADVANCED_NUMERIC)        



def build_and_evaluate_model(training_df, validation_df, data):
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), data["categorical_features"]),
            ("num", "passthrough", data["numeric_features"]),
        ]
    )

    home_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", PoissonRegressor(alpha=0.01, max_iter=1000)),
    ])
    home_model.fit(data["X_train"], data["y_train_home"])
    home_pred = home_model.predict(data["X_valid"])

    away_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", PoissonRegressor(alpha=0.01, max_iter=1000)),
    ])
    away_model.fit(data["X_train"], data["y_train_away"])
    away_pred = away_model.predict(data["X_valid"])

    total_pred = home_pred + away_pred
    actual_total = data["y_valid_home"] + data["y_valid_away"]

    mae = mean_absolute_error(actual_total, total_pred)
    rmse = root_mean_squared_error(actual_total, total_pred)

    baseline_pred = np.repeat(training_df["total_goals"].mean(), len(validation_df))
    baseline_mae = mean_absolute_error(actual_total, baseline_pred)

    print(f"MAE: {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"Naive-mean baseline MAE: {baseline_mae:.3f}")

    return {"mae": mae, "rmse": rmse, "baseline_mae": baseline_mae}

