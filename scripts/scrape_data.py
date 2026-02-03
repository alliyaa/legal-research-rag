import sys
from pathlib import Path
import argparse

sys.path.append(str(Path(__file__).parent.parent))

from src.data.scraper import SupremeCourtScraper, SECFilingScraper, scrape_sample_contracts
from src.config import RAW_DATA_DIR


def scrape_supreme_court_data(output_dir: Path, start_year: int, end_year: int):
    print("Starting Supreme Court data scraping...")
    
    scraper = SupremeCourtScraper(output_dir / "supreme_court")
    
    opinions = scraper.scrape_multiple_years(start_year, end_year)
    print(f"Found {len(opinions)} opinions")
    
    scraper.download_all(opinions)
    
    print("Supreme Court data scraping complete")


def scrape_sec_filings(output_dir: Path, ciks: list, filing_type: str = "10-K"):
    print("Starting SEC filings scraping...")
    
    scraper = SECFilingScraper(output_dir / "sec_filings")
    
    all_filings = []
    for cik in ciks:
        print(f"Scraping CIK: {cik}")
        filings = scraper.search_filings(cik, filing_type=filing_type, count=5)
        all_filings.extend(filings)
    
    print(f"Found {len(all_filings)} filings")
    
    for filing in all_filings:
        scraper.download_filing(filing)
    
    print("SEC filings scraping complete")


def scrape_contracts(output_dir: Path, num_samples: int = 50):
    print("Starting contract scraping...")
    
    contracts = scrape_sample_contracts(output_dir / "contracts", num_samples)
    
    print(f"Scraped {len(contracts)} contracts")
    print("Contract scraping complete")


def main():
    parser = argparse.ArgumentParser(description="Scrape legal documents")
    parser.add_argument(
        "--source",
        choices=["supreme_court", "sec", "contracts", "all"],
        default="all",
        help="Data source to scrape"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RAW_DATA_DIR,
        help="Output directory for scraped data"
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2020,
        help="Start year for Supreme Court opinions"
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2023,
        help="End year for Supreme Court opinions"
    )
    parser.add_argument(
        "--ciks",
        nargs="+",
        default=["0000320193", "0001018724", "0001652044"],
        help="CIK numbers for SEC filings (Apple, Amazon, Google)"
    )
    parser.add_argument(
        "--num-contracts",
        type=int,
        default=50,
        help="Number of contracts to scrape"
    )
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.source in ["supreme_court", "all"]:
        scrape_supreme_court_data(output_dir, args.start_year, args.end_year)
    
    if args.source in ["sec", "all"]:
        scrape_sec_filings(output_dir, args.ciks)
    
    if args.source in ["contracts", "all"]:
        scrape_contracts(output_dir, args.num_contracts)
    
    print("\nData scraping complete!")
    print(f"Data saved to: {output_dir}")


if __name__ == "__main__":
    main()
