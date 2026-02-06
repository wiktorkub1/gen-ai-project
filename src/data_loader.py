import os
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    UnstructuredMarkdownLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from .config import Config, get_config


@dataclass
class LoaderStats:
    total_files: int
    total_documents: int  # After dividing into chunks
    total_characters: int
    avg_chunk_size: float
    file_types: dict


class DocumentLoader:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def load_documents(self, path: Optional[Path] = None) -> List[Document]:
        documents_path = path or self.config.documents_path

        if not documents_path.exists():
            raise FileNotFoundError(
                f"Directory with documents does not exist: {documents_path}"
            )

        all_documents = []

        md_loader = DirectoryLoader(
            str(documents_path),
            glob="**/*.md",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"}
        )
        try:
            md_docs = md_loader.load()
            all_documents.extend(md_docs)
            print(f"Loaded {len(md_docs)} .md files")
        except Exception as e:
            print(f"Error while loading .md files: {e}")

        print(f"Loaded {len(all_documents)} documents")

        return all_documents

    # Dividing into chunks
    def split_documents(self, documents: List[Document]) -> List[Document]:
        if not self.text_splitter:
            raise ValueError("text_splitter has not been initialized")

        chunks = self.text_splitter.split_documents(documents)

        print(f"Splitted into {len(chunks)} chunks")

        return chunks

    def load_and_split(self, path: Optional[Path] = None) -> List[Document]:
        documents = self.load_documents(path)
        chunks = self.split_documents(documents)
        return chunks

    def get_stats(self, documents: List[Document]) -> LoaderStats:
        sources = set()
        total_chars = 0
        file_types = {}

        for doc in documents:
            source = doc.metadata.get("source", "unknown")
            sources.add(source)
            total_chars += len(doc.page_content)

            ext = Path(source).suffix.lower() if source != "unknown" else ".unknown"
            file_types[ext] = file_types.get(ext, 0) + 1

        return LoaderStats(
            total_files=len(sources),
            total_documents=len(documents),
            total_characters=total_chars,
            avg_chunk_size=total_chars / len(documents) if documents else 0,
            file_types=file_types
        )


if __name__ == "__main__":
    try:
        loader = DocumentLoader()
        docs = loader.load_and_split()
        stats = loader.get_stats(docs)

        print("\nStats:")
        print(f" Files: {stats.total_files}")
        print(f" Chunks: {stats.total_documents}")
        print(f" Chars: {stats.total_characters:,}")
        print(f" Avg chunk size: {stats.avg_chunk_size:.0f}")

    except Exception as e:
        print(f"Error: {e}")
