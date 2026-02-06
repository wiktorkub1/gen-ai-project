import os
import requests
from pathlib import Path

# OWASP Top 10 (2025)
OWASP_DOCS = [
"A01_2025-Broken_Access_Control.md",
"A02_2025-Security_Misconfiguration.md",
"A03_2025-Software_Supply_Chain_Failures.md",
"A04_2025-Cryptographic_Failures.md",
"A05_2025-Injection.md",
"A06_2025-Insecure_Design.md",
"A07_2025-Authentication_Failures.md",
"A08_2025-Software_or_Data_Integrity_Failures.md",
"A09_2025-Security_Logging_and_Alerting_Failures.md",
"A10_2025-Mishandling_of_Exceptional_Conditions.md"
]

URL = "https://raw.githubusercontent.com/OWASP/Top10/refs/heads/master/2025/docs/en/"

def download_owasp_data(output_dir: str = "data/documents") -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("Downloading OWASP Top 10")
    print(f"Destination directory: {output_path.absolute()}\n")
    
    downloaded = 0
    failed = 0
    
    for doc in OWASP_DOCS:
        file_path = output_path / doc
        
        try:
            print(f"{doc}...", end=" ")
            
            response = requests.get(URL + doc, timeout=30)
            response.raise_for_status()

            with open(file_path, "w", encoding="utf-8") as f:
                f.write(response.text)
            
            print(f"Downloaded file {doc}")
            downloaded += 1
            
        except requests.RequestException as e:
            print(f"({e})")
            failed += 1

    print(f"Summary:")
    print(f" Downloaded: {downloaded}")
    print(f" Failed: {failed}")
    print(f" Location: {output_path.absolute()}")
    
    if downloaded > 0:
        print(f"\nDownloading success")


if __name__ == "__main__":
    import sys

    print("Checking internet connection")
    requests.head("https://github.com", timeout=5)
    download_owasp_data()
