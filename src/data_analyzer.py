import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from langchain_core.documents import Document

from .data_loader import DocumentLoader
from .config import Config, get_config


@dataclass
class TextStatistics:
    # Single chunk stats
    source: str
    char_count: int
    word_count: int
    sentence_count: int
    avg_word_length: float
    unique_words: int
    lexical_diversity: float  # unique_words / word_count


@dataclass
class AllFilesStatistics:
    """Statystyki całego korpusu dokumentów."""
    total_documents: int
    total_chunks: int
    total_characters: int
    total_words: int
    total_sentences: int
    avg_chunk_length: float
    std_chunk_length: float
    min_chunk_length: int
    max_chunk_length: int
    most_common_words: List[Tuple[str, int]]
    vocabulary_size: int


class DataAnalyzer:
    # English stop words
    STOP_WORDS = {
        "the", "a", "an", "and", "or", "is", "are", "was", "were", "be",
        "been", "being", "have", "has", "had", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "must", "shall", "can",
        "of", "to", "in", "for", "on", "with", "at", "by", "from", "as",
        "into", "through", "that", "this", "these", "those", "it", "its",
        "if", "then", "than", "when", "where", "what", "which", "who",
        "you", "your", "we", "our", "they", "their", "he", "she", "him",
        "her", "all", "each", "any", "some", "no", "not", "only", "also"
    }

    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        # Ustaw styl wykresów
        plt.style.use('seaborn-v0_8-whitegrid')

    def _tokenize(self, text: str) -> List[str]:
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())

        words = [w for w in words if len(w) >= 2]
        return words

    def _count_sentences(self, text: str) -> int:
        sentences = re.split(r'[.!?]+', text)
        # Filter empty elements
        sentences = [s.strip() for s in sentences if s.strip()]
        return len(sentences)

    def analyze_document(self, doc: Document) -> TextStatistics:
        text = doc.page_content
        source = doc.metadata.get("source", "unknown")

        words = self._tokenize(text)
        unique = set(words)

        return TextStatistics(
            source=source,
            char_count=len(text),
            word_count=len(words),
            sentence_count=self._count_sentences(text),
            avg_word_length=np.mean([len(w) for w in words]) if words else 0,
            unique_words=len(unique),
            lexical_diversity=len(unique) / len(words) if words else 0
        )

    def analyze_all_documents(self, documents: List[Document]) -> AllFilesStatistics:
        if not documents:
            raise ValueError("Lista dokumentów jest pusta!")

        # Gather stats for every doc
        doc_stats = [self.analyze_document(doc) for doc in documents]

        # All words for frequency analysis
        all_words = []
        for doc in documents:
            words = self._tokenize(doc.page_content)
            words = [w for w in words if w not in self.STOP_WORDS]
            all_words.extend(words)

        char_counts = [s.char_count for s in doc_stats]

        return AllFilesStatistics(
            total_documents=len(set(s.source for s in doc_stats)),
            total_chunks=len(documents),
            total_characters=sum(char_counts),
            total_words=sum(s.word_count for s in doc_stats),
            total_sentences=sum(s.sentence_count for s in doc_stats),
            avg_chunk_length=float(np.mean(char_counts)),
            std_chunk_length=float(np.std(char_counts)),
            min_chunk_length=min(char_counts),
            max_chunk_length=max(char_counts),
            most_common_words=Counter(all_words).most_common(20),
            vocabulary_size=len(set(all_words))
        )

    def create_dataframe(self, documents: List[Document]) -> pd.DataFrame:
        stats = [self.analyze_document(doc) for doc in documents]

        return pd.DataFrame([
            {
                "source": s.source,
                "char_count": s.char_count,
                "word_count": s.word_count,
                "sentence_count": s.sentence_count,
                "avg_word_length": s.avg_word_length,
                "unique_words": s.unique_words,
                "lexical_diversity": s.lexical_diversity
            }
            for s in stats
        ])

    def plot_distributions(
        self,
        documents: List[Document],
        save_path: Optional[Path] = None
    ) -> None:

        df = self.create_dataframe(documents)

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle("Statistical analysis of documents", fontsize=14, fontweight='bold')

        # Plot 1: Chunks length histogram  (char_count)
        axes[0, 0].hist(df["char_count"], bins=30, edgecolor="black", alpha=0.7, color='steelblue')
        axes[0, 0].set_title("Chunks lengths (chars)")
        axes[0, 0].set_xlabel("Char count")
        axes[0, 0].set_ylabel("Frequency")
        axes[0, 0].axvline(df["char_count"].mean(), color='red', linestyle='--', label=f'Average: {df["char_count"].mean():.0f}')
        axes[0, 0].legend()

        # Plot 2: Words count histogram
        axes[0, 1].hist(df["word_count"], bins=30, edgecolor="black", alpha=0.7, color='forestgreen')
        axes[0, 1].set_title("Words count in chunks")
        axes[0, 1].set_xlabel("Words count")
        axes[0, 1].set_ylabel("Frequency")
        axes[0, 1].axvline(df["word_count"].mean(), color='red', linestyle='--', label=f'Average: {df["word_count"].mean():.0f}')
        axes[0, 1].legend()

        # Plot 3: Boxplot of lexical diversity
        box_data = axes[1, 0].boxplot(df["lexical_diversity"], patch_artist=True)
        box_data['boxes'][0].set_facecolor('coral')
        axes[1, 0].set_title("Lexical diversity (unique/total)")
        axes[1, 0].set_ylabel("Diversity coefficient")
        axes[1, 0].set_xticklabels(['Chunks'])

        # Plot 4: Scatter - words count vs avg length of word
        scatter = axes[1, 1].scatter(
            df["word_count"],
            df["avg_word_length"],
            alpha=0.5,
            c=df["lexical_diversity"],
            cmap='viridis',
            edgecolors='black',
            linewidth=0.5
        )
        axes[1, 1].set_title("Words count vs avg length of word")
        axes[1, 1].set_xlabel("Words count")
        axes[1, 1].set_ylabel("Average length of word")
        plt.colorbar(scatter, ax=axes[1, 1], label='Diversity')

        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Plots saved to: {save_path}")
        else:
            plt.show()

        plt.close()

    def plot_word_frequency(
        self,
        documents: List[Document],
        top_n: int = 20,
        save_path: Optional[Path] = None
    ) -> None:

        all_words = []
        for doc in documents:
            words = self._tokenize(doc.page_content)
            words = [w for w in words if w not in self.STOP_WORDS]
            all_words.extend(words)

        word_counts = Counter(all_words).most_common(top_n)

        if not word_counts:
            print("Missing words")
            return

        words, counts = zip(*word_counts)

        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(words)), counts, color='steelblue', edgecolor='black')
        plt.yticks(range(len(words)), words)
        plt.xlabel("Occurrence frequency")
        plt.ylabel("Word")
        plt.title(f"Top {top_n} most common words (without stop words)", fontweight='bold')
        plt.gca().invert_yaxis()

        for bar, count in zip(bars, counts):
            plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    str(count), va='center', fontsize=9)

        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Plot saved to: {save_path}")
        else:
            plt.show()

        plt.close()

    def generate_report(self, documents: List[Document]) -> str:
        stats = self.analyze_all_documents(documents)

        report = f"""
╔══════════════════════════════════════════════════════════════╗
║                    RAPORT ANALIZY DANYCH                      ║
╚══════════════════════════════════════════════════════════════╝

 INFORMACJE O WSZYSTKICH DOKUMENTACH
   • Liczba dokumentów źródłowych: {stats.total_documents}
   • Liczba chunków: {stats.total_chunks}
   • Całkowita liczba znaków: {stats.total_characters:,}
   • Całkowita liczba słów: {stats.total_words:,}
   • Całkowita liczba zdań: {stats.total_sentences:,}

 STATYSTYKI CHUNKÓW
   • Średnia długość: {stats.avg_chunk_length:.1f} znaków
   • Odchylenie standardowe: {stats.std_chunk_length:.1f}
   • Minimum: {stats.min_chunk_length} znaków
   • Maksimum: {stats.max_chunk_length} znaków

 SŁOWNICTWO
   • Rozmiar słownika: {stats.vocabulary_size:,} unikalnych słów

 TOP 10 NAJCZĘSTSZYCH SŁÓW (bez stop words)
"""
        for i, (word, count) in enumerate(stats.most_common_words[:10], 1):
            report += f"   {i:2}. {word}: {count}\n"

        return report


if __name__ == "__main__":
    try:
        from .data_loader import DocumentLoader

        loader = DocumentLoader()
        docs = loader.load_and_split()

        analyzer = DataAnalyzer()
        report = analyzer.generate_report(docs)
        print(report)

        analyzer.plot_distributions(docs, Path("docs/distributions.png"))
        analyzer.plot_word_frequency(docs, save_path=Path("docs/word_freq.png"))
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
