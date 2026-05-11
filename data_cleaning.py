import pandas as pd


def analyse_data(df):
    print("DataFrame Info:")
    print(df.info())
    print("\nMissing Values:")
    print(df.isnull().sum().sort_values(ascending=False))
    print("\nUnique Home Teams:")
    print(df.groupby("home_team")["home_id"].nunique().sort_values(ascending=False))
    print("\nSeason Check:")
    print(df.groupby("season")["date"].agg(["min", "max"]))
    print("\nSummary Statistics:")
    print(df.describe())


def clean_data(df):
    """Basic cleaning: parse dates, add total goals column."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"].str.replace("Z", "", regex=False)).dt.date
    df["total_goals"] = df["home_goals"] + df["away_goals"]
    return df


def _team_long_format(df):
    """Change match rows into one row per (team, match) with their xG and goals."""
    home = df[["date", "home_team", "home_xg", "home_goals", "away_goals"]].rename(
        columns={
            "home_team": "team",
            "home_xg": "xg_for",
            "home_goals": "goals_for",
            "away_goals": "goals_against",
        }
    )
    away = df[["date", "away_team", "away_xg", "away_goals", "home_goals"]].rename(
        columns={
            "away_team": "team",
            "away_xg": "xg_for",
            "away_goals": "goals_for",
            "home_goals": "goals_against",
        }
    )
    return pd.concat([home, away]).sort_values(["team", "date"])


def add_features(df, window=5):
    """Add rolling average features for xG and goals over the last `window` matches for each team."""
    team_form = _team_long_format(df)

    grouped = team_form.groupby("team")
    team_form["rolling_xg_for"] = grouped["xg_for"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )
    team_form["rolling_goals_for"] = grouped["goals_for"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )
    team_form["rolling_goals_against"] = grouped["goals_against"].transform(
        lambda x: x.shift(1).rolling(window, min_periods=1).mean()
    )

    feature_cols = ["rolling_xg_for", "rolling_goals_for", "rolling_goals_against"]
    team_form = (
        team_form.groupby(["team", "date"], as_index=False)[feature_cols].mean()
    )

    home_features = team_form.rename(
        columns={
            "team": "home_team",
            "rolling_xg_for": "home_team_avg_xg_last5",
            "rolling_goals_for": "home_team_avg_goals_for_last5",
            "rolling_goals_against": "home_team_avg_goals_against_last5",
        }
    )
    away_features = team_form.rename(
        columns={
            "team": "away_team",
            "rolling_xg_for": "away_team_avg_xg_last5",
            "rolling_goals_for": "away_team_avg_goals_for_last5",
            "rolling_goals_against": "away_team_avg_goals_against_last5",
        }
    )

    df = df.merge(home_features, on=["date", "home_team"], how="left", validate="m:1")
    df = df.merge(away_features, on=["date", "away_team"], how="left", validate="m:1")

    return df.fillna(0)