import requests
from bs4 import BeautifulSoup
import time
import json
from pathlib import Path
from typing import List, Dict
import re
from urllib.parse import urljoin
from tqdm import tqdm

class SupremeCourtScraper:
    def __init__(self, output_dir: Path):
        self.base_url = "https://www.supremecourt.gov"
        self.opinions_url = f"{self.base_url}/opinions/slipopinion/21"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def scrape_opinion_links(self, year: int = 2023) -> List[Dict]:
        opinions = []
        url = f"{self.base_url}/opinions/slipopinion/{year % 100}"
        
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            rows = soup.find_all('tr')
            for row in rows:
                cells = row.find_all('td')
                if len(cells) >= 3:
                    date = cells[0].get_text(strip=True)
                    docket = cells[1].get_text(strip=True)
                    name_cell = cells[2]
                    
                    link = name_cell.find('a')
                    if link and link.get('href'):
                        pdf_url = urljoin(self.base_url, link['href'])
                        case_name = name_cell.get_text(strip=True)
                        
                        opinions.append({
                            'date': date,
                            'docket': docket,
                            'name': case_name,
                            'url': pdf_url,
                            'year': year
                        })
        except Exception as e:
            print(f"Error scraping year {year}: {e}")
        
        return opinions
    
    def download_opinion(self, opinion: Dict) -> bool:
        try:
            response = self.session.get(opinion['url'], timeout=30)
            response.raise_for_status()
            
            filename = f"{opinion['docket'].replace('/', '-')}_{opinion['year']}.pdf"
            filepath = self.output_dir / filename
            
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            opinion['local_path'] = str(filepath)
            return True
        except Exception as e:
            print(f"Error downloading {opinion['name']}: {e}")
            return False
    
    def scrape_multiple_years(self, start_year: int, end_year: int) -> List[Dict]:
        all_opinions = []
        
        for year in range(start_year, end_year + 1):
            print(f"Scraping opinions from {year}...")
            opinions = self.scrape_opinion_links(year)
            all_opinions.extend(opinions)
            time.sleep(2)
        
        metadata_file = self.output_dir / "metadata.json"
        with open(metadata_file, 'w') as f:
            json.dump(all_opinions, f, indent=2)
        
        return all_opinions
    
    def download_all(self, opinions: List[Dict]) -> None:
        successful = 0
        for opinion in tqdm(opinions, desc="Downloading PDFs"):
            if self.download_opinion(opinion):
                successful += 1
            time.sleep(1)
        
        print(f"Successfully downloaded {successful}/{len(opinions)} opinions")


class SECFilingScraper:
    def __init__(self, output_dir: Path):
        self.base_url = "https://www.sec.gov"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Research research@example.com',
            'Accept-Encoding': 'gzip, deflate',
            'Host': 'www.sec.gov'
        })
    
    def search_filings(self, cik: str, filing_type: str = "10-K", count: int = 10) -> List[Dict]:
        filings = []
        search_url = f"{self.base_url}/cgi-bin/browse-edgar"
        
        params = {
            'action': 'getcompany',
            'CIK': cik,
            'type': filing_type,
            'dateb': '',
            'owner': 'exclude',
            'count': count,
            'search_text': ''
        }
        
        try:
            response = self.session.get(search_url, params=params, timeout=10)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')
            
            table = soup.find('table', {'class': 'tableFile2'})
            if table:
                rows = table.find_all('tr')[1:]
                for row in rows:
                    cells = row.find_all('td')
                    if len(cells) >= 4:
                        filing_type_cell = cells[0].get_text(strip=True)
                        filing_date = cells[3].get_text(strip=True)
                        doc_link = cells[1].find('a')
                        
                        if doc_link:
                            doc_url = urljoin(self.base_url, doc_link['href'])
                            filings.append({
                                'cik': cik,
                                'type': filing_type_cell,
                                'date': filing_date,
                                'url': doc_url
                            })
        except Exception as e:
            print(f"Error searching filings for CIK {cik}: {e}")
        
        time.sleep(0.5)
        return filings
    
    def download_filing(self, filing: Dict) -> bool:
        try:
            response = self.session.get(filing['url'], timeout=30)
            response.raise_for_status()
            
            filename = f"{filing['cik']}_{filing['type']}_{filing['date']}.html"
            filepath = self.output_dir / filename
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(response.text)
            
            filing['local_path'] = str(filepath)
            return True
        except Exception as e:
            print(f"Error downloading filing: {e}")
            return False


def scrape_sample_contracts(output_dir: Path, num_samples: int = 50) -> List[Dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    contracts_url = "https://www.lawinsider.com/contracts"
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    })
    
    contracts = []
    
    try:
        response = session.get(contracts_url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        
        links = soup.find_all('a', href=re.compile(r'/contracts/'))[:num_samples]
        
        for link in tqdm(links, desc="Scraping contracts"):
            try:
                contract_url = urljoin(contracts_url, link['href'])
                contract_response = session.get(contract_url, timeout=10)
                contract_response.raise_for_status()
                
                contract_soup = BeautifulSoup(contract_response.content, 'html.parser')
                title = contract_soup.find('h1')
                content_div = contract_soup.find('div', {'class': 'contract-text'})
                
                if title and content_div:
                    contract_title = title.get_text(strip=True)
                    contract_text = content_div.get_text(separator='\n', strip=True)
                    
                    filename = re.sub(r'[^\w\s-]', '', contract_title)[:50] + '.txt'
                    filepath = output_dir / filename
                    
                    with open(filepath, 'w', encoding='utf-8') as f:
                        f.write(f"Title: {contract_title}\n\n")
                        f.write(contract_text)
                    
                    contracts.append({
                        'title': contract_title,
                        'url': contract_url,
                        'local_path': str(filepath)
                    })
                
                time.sleep(1)
            except Exception as e:
                print(f"Error scraping contract: {e}")
                continue
    except Exception as e:
        print(f"Error accessing contracts page: {e}")
    
    return contracts
