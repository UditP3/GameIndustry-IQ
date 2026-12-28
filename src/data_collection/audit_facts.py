import json

from config.companies import COMPANIES
from config.settings import RAW_DATA_DIR


REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
]


def audit_company(ticker, company):

    filepath = RAW_DATA_DIR / f"{ticker}_companyfacts.json"

    with filepath.open("r", encoding="utf-8") as file:
        data = json.load(file)

    facts = data.get("facts", {}).get("us-gaap", {})

    print("\n" + "=" * 65)
    print(f"REVENUE AUDIT: {company['name']}")
    print("=" * 65)

    for tag in REVENUE_TAGS:

        if tag not in facts:
            print(f"\n{tag}: NOT AVAILABLE")
            continue

        print(f"\nTAG: {tag}")

        units = facts[tag].get("units", {})

        for unit, observations in units.items():

            print(f"Unit: {unit}")
            print(f"Total observations: {len(observations)}")

            forms = {}

            for item in observations:
                form = item.get("form", "Unknown")
                forms[form] = forms.get(form, 0) + 1

            print("Forms:", forms)

            dates = [
                item.get("end")
                for item in observations
                if item.get("end")
            ]

            if dates:
                print("Date range:", min(dates), "to", max(dates))

            print("\nRecent observations:")

            for item in observations[-5:]:
                print({
                    "start": item.get("start"),
                    "end": item.get("end"),
                    "filed": item.get("filed"),
                    "form": item.get("form"),
                    "value": item.get("val"),
                    "frame": item.get("frame"),
                })

    print("\nPOSSIBLE ADDITIONAL REVENUE TAGS:")

    matching_tags = [
        tag for tag in facts
        if "Revenue" in tag or "SalesRevenue" in tag
    ]

    for tag in matching_tags:
        print(tag)


if __name__ == "__main__":

    for ticker, company in COMPANIES.items():
        audit_company(ticker, company)
