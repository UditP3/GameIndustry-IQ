
import pandas as pd

from src.models.forecasting_dataset import (
    build_forecasting_datasets,
)
from src.models.train import (
    train_company_models,
    FEATURE_COLUMNS,
)
from src.models.evaluate import chronological_split
from config.settings import PROCESSED_DATA_DIR


def main():
    datasets = build_forecasting_datasets()

    interpretation_rows = []

    for ticker, company_df in datasets.items():

        print("\n" + "=" * 60)
        print(f"{ticker} — MODEL INTERPRETATION")
        print("=" * 60)

        trained_models = train_company_models(
            company_df,
            ticker,
        )

        for model_name, model_data in trained_models.items():

            model = model_data["model"]
            results = model_data["results"].copy()

            results["error"] = (
                results["actual_revenue"]
                - results["predicted_revenue"]
            )

            results["absolute_error"] = results["error"].abs()

            print(f"\n{model_name}")
            print("-" * 40)

            print(
                results[
                    [
                        "period_end",
                        "actual_revenue",
                        "predicted_revenue",
                        "error",
                    ]
                ].to_string(index=False)
            )

            print(
                f"\nMean signed error: "
                f"${results['error'].mean():,.2f}"
            )

            print(
                f"Mean absolute error: "
                f"${results['absolute_error'].mean():,.2f}"
            )

            # Extract Linear Regression coefficients.
            if model_name == "Linear Regression":

                regression = model.named_steps["model"]

                for feature, coefficient in zip(
                    FEATURE_COLUMNS,
                    regression.coef_,
                ):
                    interpretation_rows.append({
                        "ticker": ticker,
                        "model": model_name,
                        "feature": feature,
                        "importance": float(coefficient),
                        "importance_type": "coefficient",
                    })

            # Extract Random Forest feature importance.
            elif model_name == "Random Forest":

                forest = model.named_steps["model"]

                for feature, importance in zip(
                    FEATURE_COLUMNS,
                    forest.feature_importances_,
                ):
                    interpretation_rows.append({
                        "ticker": ticker,
                        "model": model_name,
                        "feature": feature,
                        "importance": float(importance),
                        "importance_type": "feature_importance",
                    })

    interpretation_df = pd.DataFrame(interpretation_rows)

    output_path = (
        PROCESSED_DATA_DIR / "model_interpretation.csv"
    )

    interpretation_df.to_csv(output_path, index=False)

    print("\nInterpretation results saved:")
    print(output_path)


if __name__ == "__main__":
    main()
