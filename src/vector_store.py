from pathlib import Path
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from .config import Config, get_config

# Store for storing and searching for embeddings
class VectorStore:

    def __init__(
        self,
        config: Optional[Config] = None,
        persist_directory: Optional[Path] = None,
        collection_name: str = "rag_documents"
    ):
        self.config = config or get_config()
        self.persist_directory = persist_directory or self.config.chroma_path
        self.collection_name = collection_name

        self.persist_directory.mkdir(parents=True, exist_ok=True)

        self.embeddings = OpenAIEmbeddings(
            model=self.config.embedding_model,
            openai_api_key=self.config.openai_api_key
        )

        self.vectorstore: Optional[Chroma] = None

        self._load_existing_store()

    def _load_existing_store(self) -> bool:
        if self.persist_directory.exists() and any(self.persist_directory.iterdir()):
            try:
                self.vectorstore = Chroma(
                    persist_directory=str(self.persist_directory),
                    embedding_function=self.embeddings,
                    collection_name=self.collection_name
                )
                print(f" Existing database loaded from: {self.persist_directory}")
                return True
            except Exception as e:
                print(f"Error while loading database: {e}")
        return False

    def add_documents(self, documents: List[Document]) -> None:
        if not documents:
            raise ValueError("List of documents is empty")

        if not self.embeddings:
            raise ValueError("Embedding model has not been initialized")

        print(f"Indexing {len(documents)}")

        # Create vector db from documents
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=str(self.persist_directory),
            collection_name=self.collection_name
        )

        print(f" Documents have been indexed in: {self.persist_directory}")

    def similarity_search(
        self,
        query: str,
        k: Optional[int] = None
    ) -> List[Document]:
        if not self.vectorstore:
            raise ValueError("VectorStore has not been initialized")

        k = k or self.config.top_k

        results = self.vectorstore.similarity_search(query, k=k)
        return results

    def similarity_search_with_score(
        self,
        query: str,
        k: Optional[int] = None
    ) -> List[Tuple[Document, float]]:
        if not self.vectorstore:
            raise ValueError("VectorStore has not been initialized")

        k = k or self.config.top_k

        # List of (doc, similiarity_result)
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return results

    def as_retriever(self, **kwargs):
        if not self.vectorstore:
            raise ValueError("VectorStore has not been initialized")

        search_kwargs = kwargs.pop("search_kwargs", {"k": self.config.top_k})

        # LangChain Retriever for usage in chains
        return self.vectorstore.as_retriever(
            search_kwargs=search_kwargs,
            **kwargs
        )

    def delete_collection(self) -> None:
        if self.vectorstore:
            self.vectorstore.delete_collection()
            print(f" Collection has been deleted: {self.collection_name}")

    def get_collection_stats(self) -> dict:
        if not self.vectorstore:
            return {"error": "Store not initialized"}

        try:
            collection = self.vectorstore._collection
            return {
                "name": self.collection_name,
                "count": collection.count(),
                "persist_directory": str(self.persist_directory)
            }
        except Exception as e:
            return {"error": str(e)}


class VectorStoreFactory:
    @staticmethod
    def create(
        store_type: str = "chroma",
        config: Optional[Config] = None,
        **kwargs
    ) -> VectorStore:
        if store_type == "chroma":
            return VectorStore(config=config, **kwargs)
        else:
            raise ValueError(f"Unknown type: {store_type}")


if __name__ == "__main__":
    try:
        from .data_loader import DocumentLoader

        loader = DocumentLoader()
        docs = loader.load_and_split()

        store = VectorStore()
        store.add_documents(docs)

        query = "Co to jest SQL Injection?"
        results = store.similarity_search_with_score(query, k=3)
        
        print(f"\nResults for: '{query}'")
        for doc, score in results:
            source = doc.metadata.get("source", "unknown")
            print(f"\n Source: {source}")
            print(f"   Result: {score:.4f}")
            print(f"   Part: {doc.page_content[:200]}...")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
