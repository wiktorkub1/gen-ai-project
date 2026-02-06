from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
import json
import time
import re
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import Config, get_config


@dataclass
class TestCase:
    question: str
    reference_answer: str
    expected_sources: List[str] = field(default_factory=list)


@dataclass
class EvaluationResult:
    question: str
    generated_answer: str
    reference_answer: str

    rouge_1: float = 0.0
    rouge_2: float = 0.0
    rouge_l: float = 0.0
    bleu: float = 0.0
    semantic_similarity: float = 0.0
    llm_score: float = 0.0
    llm_feedback: str = ""
    sources_used: List[str] = field(default_factory=list)
    response_time: float = 0.0


@dataclass
class EvaluationSummary:
    total_questions: int
    avg_rouge_1: float
    avg_rouge_2: float
    avg_rouge_l: float
    avg_bleu: float
    avg_semantic_similarity: float
    avg_llm_score: float
    results: List[EvaluationResult]


class Evaluator:
    JUDGE_PROMPT = """Oceń jakość odpowiedzi w skali 1-5.

Pytanie: {question}

Odpowiedź wygenerowana:
{generated}

Odpowiedź referencyjna:
{reference}

Skala:
1 - Błędna lub nieadekwatna
2 - Częściowo poprawna, brakuje kluczowych informacji
3 - Poprawna, ale mogłaby być lepsza
4 - Dobra, zawiera większość potrzebnych informacji
5 - Doskonała, kompletna i precyzyjna

Odpowiedz w formacie:
Ocena: [liczba 1-5]
Uzasadnienie: [krótkie uzasadnienie]"""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or get_config()
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ['rouge1', 'rouge2', 'rougeL'],
            use_stemmer=True
        )

        # Inicjalizacja LLM i embeddings
        self.llm = ChatOpenAI(
            model=self.config.llm_model,
            temperature=0,
            openai_api_key=self.config.openai_api_key
        )

        self.embeddings = OpenAIEmbeddings(
            model=self.config.embedding_model,
            openai_api_key=self.config.openai_api_key
        )

    def compute_rouge(self, generated: str, reference: str) -> Dict[str, float]:
        """Oblicza metryki ROUGE."""
        scores = self.rouge_scorer.score(reference, generated)
        return {
            "rouge_1": scores["rouge1"].fmeasure,
            "rouge_2": scores["rouge2"].fmeasure,
            "rouge_l": scores["rougeL"].fmeasure
        }

    def compute_bleu(self, generated: str, reference: str) -> float:
        reference_tokens = [reference.lower().split()]
        generated_tokens = generated.lower().split()

        smoothing = SmoothingFunction().method1

        try:
            score = sentence_bleu(
                reference_tokens,
                generated_tokens,
                smoothing_function=smoothing
            )
            return float(score)
        except Exception:
            return 0.0

    def compute_semantic_similarity(self, generated: str, reference: str) -> float:
        if not self.embeddings:
            return 0.0

        try:
            emb_gen = self.embeddings.embed_query(generated)
            emb_ref = self.embeddings.embed_query(reference)

            emb_gen = np.array(emb_gen)
            emb_ref = np.array(emb_ref)

            similarity = np.dot(emb_gen, emb_ref) / (
                np.linalg.norm(emb_gen) * np.linalg.norm(emb_ref)
            )
            return float(similarity)
        except Exception as e:
            print(f"  Błąd obliczania podobieństwa: {e}")
            return 0.0

    def llm_judge(self, question: str, generated: str, reference: str) -> tuple[float, str]:
        if not self.llm:
            return 0.0, "LLM nie zainicjalizowany"

        prompt = self.JUDGE_PROMPT.format(
            question=question,
            generated=generated,
            reference=reference
        )

        try:
            response = self.llm.invoke(prompt)
            content = response.content

            # Parsuj ocenę z odpowiedzi
            score_match = re.search(r'Ocena:\s*(\d)', content)
            if score_match:
                score = float(score_match.group(1))
            else:
                score = 3.0  # Domyślna ocena

            # Wyciągnij uzasadnienie
            feedback_match = re.search(r'Uzasadnienie:\s*(.+)', content, re.DOTALL)
            feedback = feedback_match.group(1).strip() if feedback_match else content

            return score, feedback

        except Exception as e:
            print(f"  Błąd LLM judge: {e}")
            return 0.0, str(e)

    def evaluate_single(
        self,
        question: str,
        generated: str,
        reference: str,
        sources: List[str] = None
    ) -> EvaluationResult:

        rouge = self.compute_rouge(generated, reference)
        bleu = self.compute_bleu(generated, reference)
        semantic = self.compute_semantic_similarity(generated, reference)
        llm_score, llm_feedback = self.llm_judge(question, generated, reference)

        return EvaluationResult(
            question=question,
            generated_answer=generated,
            reference_answer=reference,
            rouge_1=rouge["rouge_1"],
            rouge_2=rouge["rouge_2"],
            rouge_l=rouge["rouge_l"],
            bleu=bleu,
            semantic_similarity=semantic,
            llm_score=llm_score,
            llm_feedback=llm_feedback,
            sources_used=sources or []
        )

    def evaluate_all(self, rag_agent, test_cases: List[TestCase]) -> EvaluationSummary:
        results = []

        for i, tc in enumerate(test_cases, 1):
            print(f" Ewaluacja {i}/{len(test_cases)}: {tc.question[:50]}...")

            start = time.time()
            response = rag_agent.ask(tc.question)
            elapsed = time.time() - start

            result = self.evaluate_single(
                question=tc.question,
                generated=response.answer,
                reference=tc.reference_answer,
                sources=response.sources
            )
            result.response_time = elapsed
            results.append(result)

            print(f"   ROUGE-L: {result.rouge_l:.3f}, LLM: {result.llm_score}/5, Czas: {elapsed:.2f}s")

        return EvaluationSummary(
            total_questions=len(results),
            avg_rouge_1=float(np.mean([r.rouge_1 for r in results])),
            avg_rouge_2=float(np.mean([r.rouge_2 for r in results])),
            avg_rouge_l=float(np.mean([r.rouge_l for r in results])),
            avg_bleu=float(np.mean([r.bleu for r in results])),
            avg_semantic_similarity=float(np.mean([r.semantic_similarity for r in results])),
            avg_llm_score=float(np.mean([r.llm_score for r in results])),
            results=results
        )

    def load_test_cases(self, path: str) -> List[TestCase]:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return [TestCase(**tc) for tc in data]

    def generate_report(self, summary: EvaluationSummary) -> str:
        avg_time = np.mean([r.response_time for r in summary.results])

        return f"""
╔══════════════════════════════════════════════════════════════╗
║                    RAPORT EWALUACJI RAG                       ║
╚══════════════════════════════════════════════════════════════╝

 PODSUMOWANIE
   • Liczba pytań testowych: {summary.total_questions}
   • Średni czas odpowiedzi: {avg_time:.2f}s
   
 METRYKI TEKSTOWE
   • ROUGE-1 (unigrams): {summary.avg_rouge_1:.4f}
   • ROUGE-2 (bigrams):  {summary.avg_rouge_2:.4f}
   • ROUGE-L (LCS):      {summary.avg_rouge_l:.4f}
   • BLEU:               {summary.avg_bleu:.4f}
   
 METRYKI SEMANTYCZNE
   • Cosine Similarity:  {summary.avg_semantic_similarity:.4f}
   
  OCENA LLM (LLM-as-Judge)
   • Średnia ocena:      {summary.avg_llm_score:.2f}/5.0

 SZCZEGÓŁY POSZCZEGÓLNYCH PYTAŃ
"""

    def save_results(self, summary: EvaluationSummary, path: str):
        data = {
            "summary": {
                "total_questions": summary.total_questions,
                "avg_rouge_1": summary.avg_rouge_1,
                "avg_rouge_2": summary.avg_rouge_2,
                "avg_rouge_l": summary.avg_rouge_l,
                "avg_bleu": summary.avg_bleu,
                "avg_semantic_similarity": summary.avg_semantic_similarity,
                "avg_llm_score": summary.avg_llm_score
            },
            "results": [
                {
                    "question": r.question,
                    "generated": r.generated_answer,
                    "reference": r.reference_answer,
                    "rouge_1": r.rouge_1,
                    "rouge_2": r.rouge_2,
                    "rouge_l": r.rouge_l,
                    "bleu": r.bleu,
                    "semantic_similarity": r.semantic_similarity,
                    "llm_score": r.llm_score,
                    "llm_feedback": r.llm_feedback,
                    "sources": r.sources_used,
                    "response_time": r.response_time
                }
                for r in summary.results
            ]
        }

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f" Wyniki zapisane do: {path}")


SAMPLE_TEST_CASES = [
    TestCase(
        question="Co to jest SQL Injection?",
        reference_answer="SQL Injection to atak polegający na wstrzykiwaniu złośliwego kodu SQL do zapytań bazodanowych. Atakujący może odczytać, zmodyfikować lub usunąć dane. Ochrona: parametryzowane zapytania, ORM, walidacja danych.",
        expected_sources=["A03_2021-Injection"]
    ),
    TestCase(
        question="Jak zabezpieczyć się przed XSS?",
        reference_answer="Ochrona przed XSS: 1) Enkodowanie wyjścia (HTML entities), 2) Content Security Policy (CSP), 3) Walidacja danych wejściowych, 4) Używanie frameworków z automatycznym escapowaniem.",
        expected_sources=["A03_2021-Injection"]
    ),
    TestCase(
        question="Czym jest CSRF?",
        reference_answer="Cross-Site Request Forgery (CSRF) to atak zmuszający użytkownika do wykonania niechcianej akcji w aplikacji, w której jest zalogowany. Ochrona: tokeny CSRF, atrybut SameSite dla cookies.",
        expected_sources=["A01_2021-Broken_Access_Control"]
    )
]


if __name__ == "__main__":
    test_cases_path = Path("tests/test_cases.json")
    test_cases_path.parent.mkdir(exist_ok=True)
    
    with open(test_cases_path, "w", encoding="utf-8") as f:
        json.dump([
            {"question": tc.question, "reference_answer": tc.reference_answer, "expected_sources": tc.expected_sources}
            for tc in SAMPLE_TEST_CASES
        ], f, ensure_ascii=False, indent=2)
    
    print(f" Zapisano przykładowe przypadki testowe do: {test_cases_path}")
