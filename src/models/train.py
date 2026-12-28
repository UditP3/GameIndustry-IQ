import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from src.models.forecasting_dataset import (
    build_forecasting_datasets,
    TARGET_COLUMN,
)


FEATURE_COLUMNS = [
    "revenue_lag_1",
    "revenue_lag_2",
    "revenue_lag_4",
    "revenue_rolling_mean_4",
    "quarter_number",
]

def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
):
    """Split data chronologically without shuffling."""

    df = df.sort_values("period_end").reset_index(drop=True)

    split_index = int(len(df) * train_ratio)

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()

    return train_df, test_df

def get_models():
    """Return the machine learning models."""

    models = {
        "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", LinearRegression()),
        ]),

        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200,
                    max_depth=3,
                    min_samples_leaf=2,
                    random_state=42,
                ),
            ),
        ]),
    }

    return models


def prepare_features(
    df: pd.DataFrame,
):
    """Separate model features and prediction target."""

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    return X, y


def train_company_models(
    company_df: pd.DataFrame,
    ticker: str,
):
    """Train and evaluate-ready models for one company."""

    train_df, test_df = chronological_split(company_df)

    X_train, y_train = prepare_features(train_df)
    X_test, y_test = prepare_features(test_df)

    models = get_models()

    trained_models = {}

    print("\n" + "=" * 60)
    print(f"{ticker} — Machine Learning Model Training")
    print("=" * 60)

    print(f"Training observations: {len(train_df)}")
    print(f"Testing observations: {len(test_df)}")

    for model_name, model in models.items():

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        results = pd.DataFrame({
            "period_end": test_df["period_end"].values,
            "actual_revenue": y_test.values,
            "predicted_revenue": predictions,
        })

        trained_models[model_name] = {
            "model": model,
            "results": results,
            "features": FEATURE_COLUMNS,
        }

        print(f"\n{model_name}")
        print("-" * 40)

        print(
            results.to_string(index=False)
        )

    return trained_models


def main():
    datasets = build_forecasting_datasets()

    all_trained_models = {}

    for ticker, company_df in datasets.items():

        trained_models = train_company_models(
            company_df,
            ticker,
        )

        all_trained_models[ticker] = trained_models

    return all_trained_models


if __name__ == "__main__":
    main()
