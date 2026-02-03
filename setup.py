#!/usr/bin/env python3

import subprocess
import sys
from pathlib import Path


def run_command(cmd, description):
    print(f"\n{'='*80}")
    print(f"{description}")
    print(f"{'='*80}")
    
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    
    if result.returncode != 0:
        print(f"Error: Command failed with code {result.returncode}")
        return False
    
    return True


def create_directories():
    print("Creating directory structure...")
    
    directories = [
        "data/raw/supreme_court",
        "data/raw/sec_filings",
        "data/raw/contracts",
        "data/processed",
        "data/embeddings",
        "logs",
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"  Created: {directory}")


def check_python_version():
    print(f"Python version: {sys.version}")
    
    if sys.version_info < (3, 8):
        print("Error: Python 3.8 or higher is required")
        return False
    
    return True


def install_dependencies():
    return run_command(
        "pip install -r requirements.txt",
        "Installing Python dependencies"
    )


def setup_environment():
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if not env_file.exists() and env_example.exists():
        print("\nCopying .env.example to .env")
        import shutil
        shutil.copy(env_example, env_file)
        print("Please edit .env with your API keys before running the system")
    elif env_file.exists():
        print("\n.env file already exists")
    else:
        print("\nWarning: No .env.example file found")


def download_nltk_data():
    print("\nDownloading NLTK data...")
    
    try:
        import nltk
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("NLTK data downloaded successfully")
        return True
    except Exception as e:
        print(f"Warning: Failed to download NLTK data: {e}")
        return False


def main():
    print("""
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║           Legal Research Assistant - RAG System Setup                     ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
    """)
    
    if not check_python_version():
        sys.exit(1)
    
    create_directories()
    
    if not install_dependencies():
        print("\nSetup failed during dependency installation")
        sys.exit(1)
    
    setup_environment()
    
    download_nltk_data()
    
    print(f"""
{'='*80}
Setup Complete!
{'='*80}

Next steps:

1. Configure API keys in .env file:
   - OPENAI_API_KEY
   - PINECONE_API_KEY
   - COHERE_API_KEY (optional)

2. Scrape legal documents:
   python scripts/scrape_data.py --source all

3. Ingest documents into vector database:
   python scripts/ingest.py --create-index --save-processed

4. Query the system:
   python scripts/query.py --interactive

5. Run web interface:
   streamlit run frontend/streamlit_app.py

For more information, see README.md
{'='*80}
    """)


if __name__ == "__main__":
    main()
