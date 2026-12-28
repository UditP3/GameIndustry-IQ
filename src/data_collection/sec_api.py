import json
import requests

from pathlib import Path


class SECApiClient:
    """Client for downloading company financial facts from SEC EDGAR."""

    def __init__(self, user_agent: str):
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "Provide a valid contact email in the SEC User-Agent."
            )

        self.headers = {
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
            "Host": "data.sec.gov",
        }

        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def get_company_facts(self, cik: str) -> dict:
        """Download all available standard XBRL facts for a company."""

        cik = str(cik).zfill(10)

        url = (
            "https://data.sec.gov/api/xbrl/companyfacts/"
            f"CIK{cik}.json"
        )

        response = self.session.get(url, timeout=60)
        response.raise_for_status()

        return response.json()

    @staticmethod
    def save_json(data: dict, filepath: Path) -> None:
        """Save downloaded data as JSON."""

        filepath.parent.mkdir(parents=True, exist_ok=True)

        with filepath.open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)

    @staticmethod
    def load_json(filepath: Path) -> dict:
        """Load an existing JSON file."""

        with filepath.open("r", encoding="utf-8") as file:
            return json.load(file)
