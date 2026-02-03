from typing import List, Dict
from dataclasses import dataclass
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter, TokenTextSplitter
import tiktoken

@dataclass
class Chunk:
    content: str
    metadata: Dict
    chunk_id: str
    doc_id: str
    chunk_index: int


class ChunkingStrategy:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk(self, text: str, metadata: Dict, doc_id: str) -> List[Chunk]:
        raise NotImplementedError


class RecursiveChunker(ChunkingStrategy):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def chunk(self, text: str, metadata: Dict, doc_id: str) -> List[Chunk]:
        chunks_text = self.splitter.split_text(text)
        chunks = []
        
        for i, chunk_text in enumerate(chunks_text):
            chunk_metadata = metadata.copy()
            chunk_metadata['chunk_index'] = i
            chunk_metadata['total_chunks'] = len(chunks_text)
            
            chunk_id = f"{doc_id}_chunk_{i}"
            
            chunks.append(Chunk(
                content=chunk_text,
                metadata=chunk_metadata,
                chunk_id=chunk_id,
                doc_id=doc_id,
                chunk_index=i
            ))
        
        return chunks


class TokenChunker(ChunkingStrategy):
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50, model: str = "gpt-4"):
        super().__init__(chunk_size, chunk_overlap)
        self.splitter = TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            model_name=model
        )
    
    def chunk(self, text: str, metadata: Dict, doc_id: str) -> List[Chunk]:
        chunks_text = self.splitter.split_text(text)
        chunks = []
        
        for i, chunk_text in enumerate(chunks_text):
            chunk_metadata = metadata.copy()
            chunk_metadata['chunk_index'] = i
            chunk_metadata['total_chunks'] = len(chunks_text)
            
            chunk_id = f"{doc_id}_chunk_{i}"
            
            chunks.append(Chunk(
                content=chunk_text,
                metadata=chunk_metadata,
                chunk_id=chunk_id,
                doc_id=doc_id,
                chunk_index=i
            ))
        
        return chunks


class SemanticChunker(ChunkingStrategy):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
    
    def chunk(self, text: str, metadata: Dict, doc_id: str) -> List[Chunk]:
        paragraphs = self._split_into_paragraphs(text)
        chunks = []
        current_chunk = []
        current_length = 0
        chunk_index = 0
        
        for para in paragraphs:
            para_length = len(para)
            
            if current_length + para_length > self.chunk_size and current_chunk:
                chunk_text = '\n\n'.join(current_chunk)
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_index'] = chunk_index
                
                chunks.append(Chunk(
                    content=chunk_text,
                    metadata=chunk_metadata,
                    chunk_id=f"{doc_id}_chunk_{chunk_index}",
                    doc_id=doc_id,
                    chunk_index=chunk_index
                ))
                
                overlap_text = current_chunk[-1] if self.chunk_overlap > 0 else ""
                current_chunk = [overlap_text, para] if overlap_text else [para]
                current_length = len(overlap_text) + para_length
                chunk_index += 1
            else:
                current_chunk.append(para)
                current_length += para_length
        
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunk_metadata = metadata.copy()
            chunk_metadata['chunk_index'] = chunk_index
            
            chunks.append(Chunk(
                content=chunk_text,
                metadata=chunk_metadata,
                chunk_id=f"{doc_id}_chunk_{chunk_index}",
                doc_id=doc_id,
                chunk_index=chunk_index
            ))
        
        for chunk in chunks:
            chunk.metadata['total_chunks'] = len(chunks)
        
        return chunks
    
    @staticmethod
    def _split_into_paragraphs(text: str) -> List[str]:
        paragraphs = re.split(r'\n\n+', text)
        return [p.strip() for p in paragraphs if p.strip()]


class LegalChunker(ChunkingStrategy):
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        super().__init__(chunk_size, chunk_overlap)
        self.section_patterns = [
            r'^I{1,3}\.\s+',
            r'^\d+\.\s+',
            r'^[A-Z]\.\s+',
            r'^Article\s+\w+',
            r'^Section\s+\d+',
            r'^§\s*\d+',
        ]
    
    def chunk(self, text: str, metadata: Dict, doc_id: str) -> List[Chunk]:
        sections = self._split_by_sections(text)
        chunks = []
        chunk_index = 0
        
        for section in sections:
            if len(section) <= self.chunk_size:
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_index'] = chunk_index
                
                chunks.append(Chunk(
                    content=section,
                    metadata=chunk_metadata,
                    chunk_id=f"{doc_id}_chunk_{chunk_index}",
                    doc_id=doc_id,
                    chunk_index=chunk_index
                ))
                chunk_index += 1
            else:
                subsections = self._further_split(section)
                for subsection in subsections:
                    chunk_metadata = metadata.copy()
                    chunk_metadata['chunk_index'] = chunk_index
                    
                    chunks.append(Chunk(
                        content=subsection,
                        metadata=chunk_metadata,
                        chunk_id=f"{doc_id}_chunk_{chunk_index}",
                        doc_id=doc_id,
                        chunk_index=chunk_index
                    ))
                    chunk_index += 1
        
        for chunk in chunks:
            chunk.metadata['total_chunks'] = len(chunks)
        
        return chunks
    
    def _split_by_sections(self, text: str) -> List[str]:
        sections = []
        current_section = []
        
        for line in text.split('\n'):
            is_section_header = any(re.match(pattern, line.strip()) for pattern in self.section_patterns)
            
            if is_section_header and current_section:
                sections.append('\n'.join(current_section))
                current_section = [line]
            else:
                current_section.append(line)
        
        if current_section:
            sections.append('\n'.join(current_section))
        
        return [s.strip() for s in sections if s.strip()]
    
    def _further_split(self, text: str) -> List[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        return splitter.split_text(text)
