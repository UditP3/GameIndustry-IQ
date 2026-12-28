
import os
import requests
import pandas as pd

from dotenv import load_dotenv

from config.companies import COMPANIES, START_YEAR
from config.settings import RAW_DATA_DIR
from src.data_collection.sec_api import SECApiClient


load_dotenv()

SEC_EMAIL = os.getenv("SEC_EMAIL")

if not SEC_EMAIL:
    raise ValueError(
        "SEC_EMAIL is missing. Add your email to the .env file."
    )


# Candidate SEC XBRL tags for each financial metric.
METRICS = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ],
    "operating_income": [
        "OperatingIncomeLoss",
    ],
    "net_income": [
        "NetIncomeLoss",
    ],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
    ],
    "goodwill_impairment": [
        "GoodwillImpairmentLoss",
    ],
    "income_tax_expense_benefit": [
        "IncomeTaxExpenseBenefit",
    ],
    "total_assets": [
        "Assets",
    ],
    "current_assets": [
        "AssetsCurrent",
    ],
    "current_liabilities": [
        "LiabilitiesCurrent",
    ],
    "total_liabilities": [
        "Liabilities",
    ],
    "cash_and_equivalents": [
        "CashAndCashEquivalentsAtCarryingValue",
    ],
    "long_term_debt": [
        "LongTermDebtNoncurrent",
    ],
}


def extract_financial_facts(company_data, company):
    """
    Extract selected financial facts from SEC Company Facts.

    Revenue is special: retain every available candidate XBRL tag.
    Other metrics use the first available candidate tag.
    """

    facts = company_data.get("facts", {}).get("us-gaap", {})

    extracted = []
    metric_report = {}

    for metric_name, candidate_tags in METRICS.items():

        available_tags = [
            tag for tag in candidate_tags
            if tag in facts
        ]

        if not available_tags:
            metric_report[metric_name] = "NOT FOUND"
            continue

        # Retain all candidate revenue concepts.
        # For other metrics, use the first available concept.
        if metric_name == "revenue":
            selected_tags = available_tags
        else:
            selected_tags = available_tags[:1]

        metric_report[metric_name] = ", ".join(selected_tags)

        for selected_tag in selected_tags:

            units = facts[selected_tag].get("units", {})

            for unit, observations in units.items():

                for item in observations:

                    if item.get("form") not in ["10-K", "10-Q"]:
                        continue

                    end_date = item.get("end")

                    if (
                        not end_date
                        or int(end_date[:4]) < START_YEAR
                    ):
                        continue

                    extracted.append({
                        "company": company["name"],
                        "ticker": company["ticker"],
                        "metric": metric_name,
                        "xbrl_tag": selected_tag,
                        "value": item.get("val"),
                        "unit": unit,
                        "start": item.get("start"),
                        "end": end_date,
                        "filed": item.get("filed"),
                        "form": item.get("form"),
                        "fiscal_year": item.get("fy"),
                        "fiscal_period": item.get("fp"),
                        "frame": item.get("frame"),
                        "accession_number": item.get("accn"),
                    })

    return extracted, metric_report


def collect_all_companies():

    client = SECApiClient(
        user_agent=f"GameIndustryIQ Research {SEC_EMAIL}"
    )

    all_records = []

    for ticker, company in COMPANIES.items():

        print(f"\nCollecting data for {company['name']}...")

        cik = company["cik"]

        raw_file = RAW_DATA_DIR / f"{ticker}_companyfacts.json"

        try:

            if raw_file.exists():
                print("Loading existing raw JSON...")
                company_data = client.load_json(raw_file)

            else:
                print("Downloading from SEC EDGAR...")
                company_data = client.get_company_facts(cik)
                client.save_json(company_data, raw_file)

            records, report = extract_financial_facts(
                company_data,
                company
            )

            all_records.extend(records)

            print(f"Extracted {len(records)} observations.")
            print("\nAvailable metrics:")

            for metric, tag in report.items():
                print(f"  {metric}: {tag}")

        except requests.RequestException as error:
            print(f"SEC request failed for {ticker}: {error}")

    if not all_records:
        raise RuntimeError(
            "No financial observations were collected."
        )

    output = pd.DataFrame(all_records)

    output_path = RAW_DATA_DIR / "financial_facts.csv"

    output.to_csv(output_path, index=False)

    print("\n-----------------------------------")
    print("DATA COLLECTION COMPLETED")
    print("-----------------------------------")
    print(f"Total observations: {len(output)}")
    print(f"Companies: {output['ticker'].nunique()}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    collect_all_companies()
