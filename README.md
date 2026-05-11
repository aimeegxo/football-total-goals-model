## Objective

Predict total goals scored in a football match using data provided and assess the model against an appropriate benchmark



## Approach

I framed total goals as the sum of two count processes (home and away goals), and modelled each separately with a poisson regressor, then summed up these predictions.

- Goals are non-negative count data, Poisson is the natural choice for count data.
- I modelled home and away separately, preserving home advantage.



## Pipeline

- data_cleaning.py: gets raw data information, parses dates & builds rolling features
- model.py: splits data into training and validation by season, configures feature depending on model and evaluates 
- model_runner.py: functions that separate two different models versions; baseline and an advanced with custom features
- executer.py: where the model is run




## Models

Baseline Model: Team name, league, game week, neutral venue flag, crowd flag

Advanced Model: Baseline features + rolling last 5 xG for, goals for, goals against (home & away)




## Data Handling
- Missing values: A small number of matches have missing xG. I kept these rows because xG is only used to build rolling averages, and `pandas.rolling()` handles NaN (the window mean is computed over the non-null entries). Dropping them would have discarded usable goals data unnecessarily.
- Dates were stored as ISO strings with trailing `Z`; parsed to `datetime.date` for consistent merging.
- Verified no duplicate `(date, team)` rows before merging rolling features (`validate="m:1"` in the merge guards against this).
- Training data: Seasons 2018/2019 -> 2024/2025
- Validation data: Seasons 2025/2026
- I deliberately excluded `home_xg` and `away_xg` from features - xG is a post-match statistic, so using it directly would leak future information and make the model unsuitable for pre-match pricing.
- Rolling features use '.shift(1)' before '.rolling(5)' to ensure there's no target leakage; the current match never contributes to its own features 



## Results

| Model              |   MAE   |  RMSE  |
| ------------------ | :-----: | :----: |
| Naïve mean         |  1.233  |   —    |
| Baseline Poisson   |  1.213  | 1.510  |
| Advanced Poisson   |  1.214  | 1.509  |


Both Poisson models beat the naive baseline by ~0.02 MAE. The advanced model however, did not improve over the baseline.




## Discussion

I believe, once the team identity was one-hot encoded, the model already learned each team's long run scoring strength implicitly. Rolling xG / goals features are highly correlated with these team coefficients and add little new information.

Note: I did try to drop the team dummies and rely on form, however when done, MAE worsened due to losing the long-run signal


*Strengths*: Leakage free pre-match model, simple, interpretable, fast to train, beats non-trivial naive baseline, clean project structure.

*Limitations*:
Poisson assumption is strict; it assumes the average and spread of goals are the same, but in reality the variation is usually higher.
Home and away games are treated separately; this ignores the fact that both teams affect each other during a match. 



## Future Refinements

- Dixon-Coles model to better capture football scores using attack and defence strengths for each team.
- Elo ratings that update after every match to reflect current team strength more dynamically.
- Negative Binomial to better handle the extra variability in goals.