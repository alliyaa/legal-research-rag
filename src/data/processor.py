from pathlib import Path
from typing import List, Dict, Optional
import re
from pypdf import PdfReader
from bs4 import BeautifulSoup
import json
from dataclasses import dataclass, asdict
from datetime import datetime

@dataclass
class Document:
    content: str
    metadata: Dict
    doc_id: str
    source: str
    
    def to_dict(self):
        return asdict(self)


class DocumentProcessor:
    def __init__(self):
        self.supported_formats = {'.pdf', '.txt', '.html', '.json'}
    
    def process_pdf(self, filepath: Path) -> Optional[Document]:
        try:
            reader = PdfReader(filepath)
            text_parts = []
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    text_parts.append(text)
            
            full_text = '\n\n'.join(text_parts)
            full_text = self.clean_text(full_text)
            
            metadata = {
                'filename': filepath.name,
                'num_pages': len(reader.pages),
                'file_type': 'pdf',
                'processed_date': datetime.now().isoformat()
            }
            
            if reader.metadata:
                metadata.update({
                    'title': reader.metadata.get('/Title', ''),
                    'author': reader.metadata.get('/Author', ''),
                    'subject': reader.metadata.get('/Subject', ''),
                    'creator': reader.metadata.get('/Creator', '')
                })
            
            doc_id = self.generate_doc_id(filepath)
            
            return Document(
                content=full_text,
                metadata=metadata,
                doc_id=doc_id,
                source=str(filepath)
            )
        except Exception as e:
            print(f"Error processing PDF {filepath}: {e}")
            return None
    
    def process_text(self, filepath: Path) -> Optional[Document]:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            content = self.clean_text(content)
            
            metadata = {
                'filename': filepath.name,
                'file_type': 'text',
                'processed_date': datetime.now().isoformat()
            }
            
            doc_id = self.generate_doc_id(filepath)
            
            return Document(
                content=content,
                metadata=metadata,
                doc_id=doc_id,
                source=str(filepath)
            )
        except Exception as e:
            print(f"Error processing text file {filepath}: {e}")
            return None
    
    def process_html(self, filepath: Path) -> Optional[Document]:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                html_content = f.read()
            
            soup = BeautifulSoup(html_content, 'html.parser')
            
            for script in soup(["script", "style"]):
                script.decompose()
            
            text = soup.get_text(separator='\n')
            text = self.clean_text(text)
            
            title = soup.find('title')
            title_text = title.get_text() if title else ''
            
            metadata = {
                'filename': filepath.name,
                'file_type': 'html',
                'title': title_text,
                'processed_date': datetime.now().isoformat()
            }
            
            doc_id = self.generate_doc_id(filepath)
            
            return Document(
                content=text,
                metadata=metadata,
                doc_id=doc_id,
                source=str(filepath)
            )
        except Exception as e:
            print(f"Error processing HTML file {filepath}: {e}")
            return None
    
    def process_directory(self, directory: Path) -> List[Document]:
        directory = Path(directory)
        documents = []
        
        for filepath in directory.rglob('*'):
            if filepath.is_file() and filepath.suffix in self.supported_formats:
                doc = self.process_file(filepath)
                if doc:
                    documents.append(doc)
        
        return documents
    
    def process_file(self, filepath: Path) -> Optional[Document]:
        filepath = Path(filepath)
        
        if not filepath.exists():
            print(f"File not found: {filepath}")
            return None
        
        suffix = filepath.suffix.lower()
        
        if suffix == '.pdf':
            return self.process_pdf(filepath)
        elif suffix == '.txt':
            return self.process_text(filepath)
        elif suffix == '.html':
            return self.process_html(filepath)
        else:
            print(f"Unsupported file format: {suffix}")
            return None
    
    @staticmethod
    def clean_text(text: str) -> str:
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        text = re.sub(r'\t+', ' ', text)
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(line for line in lines if line)
        return text.strip()
    
    @staticmethod
    def generate_doc_id(filepath: Path) -> str:
        import hashlib
        file_str = str(filepath.absolute())
        return hashlib.md5(file_str.encode()).hexdigest()
    
    def save_documents(self, documents: List[Document], output_file: Path):
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        docs_data = [doc.to_dict() for doc in documents]
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(docs_data, f, indent=2, ensure_ascii=False)
        
        print(f"Saved {len(documents)} documents to {output_file}")
    
    def load_documents(self, input_file: Path) -> List[Document]:
        with open(input_file, 'r', encoding='utf-8') as f:
            docs_data = json.load(f)
        
        documents = [
            Document(
                content=doc['content'],
                metadata=doc['metadata'],
                doc_id=doc['doc_id'],
                source=doc['source']
            )
            for doc in docs_data
        ]
        
        return documents
