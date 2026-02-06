import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

@dataclass
class Config:
    # API keys
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    anthropic_api_key: Optional[str] = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    
    # Models
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "gpt-4o-mini"))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"))
    
    # Paths
    documents_path: Path = field(default_factory=lambda: Path(os.getenv("DOCUMENTS_PATH", "data/documents")))
    chroma_path: Path = field(default_factory=lambda: Path(os.getenv("CHROMA_PATH", "data/chroma_db")))
    
    # RAG parameters
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "4")))
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "1000")))
    chunk_overlap: int = field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "200")))
    
    # LLM parameters
    llm_temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.0")))
    
    def __post_init__(self):
        if not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY has not been passed"
                "Copy .env.example to .env and fill API key."
            )

        if isinstance(self.documents_path, str):
            self.documents_path = Path(self.documents_path)
        if isinstance(self.chroma_path, str):
            self.chroma_path = Path(self.chroma_path)
    
    def validate_paths(self) -> bool:
        if not self.documents_path.exists():
            raise FileNotFoundError(
                f"Directory with docs does not exist: {self.documents_path}\n"
                "Run: python src/download_data.py"
            )
        return True
    
    def get_project_root(self) -> Path:
        return Path(__file__).parent.parent
    
    def __repr__(self) -> str:
        return (
            f"Config(\n"
            f"  llm_model='{self.llm_model}',\n"
            f"  embedding_model='{self.embedding_model}',\n"
            f"  documents_path='{self.documents_path}',\n"
            f"  top_k={self.top_k},\n"
            f"  chunk_size={self.chunk_size}\n"
            f")"
        )


_config_instance: Optional[Config] = None


def get_config() -> Config:
    global _config_instance
    if _config_instance is None:
        _config_instance = Config()
    return _config_instance


if __name__ == "__main__":
    try:
        config = Config()
        print("Config loaded")
        print(config)
    except ValueError as e:
        print(f"Config error: {e}")
