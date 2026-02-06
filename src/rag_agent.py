from typing import List, Literal, Optional, TypedDict, Annotated
from dataclasses import dataclass, field
import operator

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

from .config import Config, get_config
from .vector_store import VectorStore

class GraphState(TypedDict):
    """
    LangGraph graph state

    attributes:
        question: question
        rewritten_question: Reformulated question (if needed)
        documents: List of downloaded documents
        generation: Generated answer
        attempts: Number of attempts
        grade: Grading of documents ("good" | "poor")
    """
    question: str
    rewritten_question: str
    documents: List[Document]
    generation: str
    attempts: int
    grade: str


class GradeDocuments(BaseModel):
    grade: Literal["relevant", "not_relevant"] = Field(
        description="Czy dokument jest relevantny do pytania: 'relevant' lub 'not_relevant'"
    )
    reasoning: str = Field(
        description="Krótkie uzasadnienie oceny"
    )


class RewrittenQuestion(BaseModel):
    question: str = Field(
        description="Przeformułowane pytanie zoptymalizowane pod wyszukiwanie"
    )


@dataclass
class AgentResponse:
    """Odpowiedź z agenta RAG."""
    answer: str
    sources: List[str]
    question: str
    rewritten_question: Optional[str] = None
    attempts: int = 1
    documents_found: int = 0


class RAGAgent:
    MAX_ATTEMPTS = 3

    GRADE_PROMPT = """Oceń czy poniższy dokument jest relevantny do pytania użytkownika.

Dokument:
{document}

Pytanie: {question}

Odpowiedz czy dokument zawiera informacje pomocne do odpowiedzi na pytanie.
Oceń jako "relevant" jeśli dokument jest choćby częściowo pomocny.
Oceń jako "not_relevant" tylko jeśli dokument zupełnie nie dotyczy tematu."""

    REWRITE_PROMPT = """Przeformułuj poniższe pytanie tak, aby lepiej pasowało do wyszukiwania 
w bazie dokumentów o cyberbezpieczeństwie.

Oryginalne pytanie: {question}

Wskazówki:
- Użyj terminologii technicznej (np. "XSS" zamiast "ataki na strony")  
- Dodaj synonimy lub powiązane pojęcia
- Uprość pytanie jeśli jest zbyt złożone
- Zachowaj intencję pytania

Przeformułowane pytanie:"""

    GENERATE_PROMPT = """Jesteś ekspertem ds. cyberbezpieczeństwa. Odpowiedz na pytanie 
na podstawie poniższego kontekstu.

Kontekst:
{context}

Pytanie: {question}

Zasady:
1. Odpowiadaj TYLKO na podstawie kontekstu
2. Jeśli kontekst nie zawiera odpowiedzi, powiedz to wprost
3. Podaj konkretne zalecenia i przykłady
4. Na końcu wymień źródła

Odpowiedź:"""

    def __init__(
        self,
        vector_store: VectorStore,
        config: Optional[Config] = None,
        model_name: Optional[str] = None
    ):
        self.config = config or get_config()
        self.vector_store = vector_store

        self.llm = ChatOpenAI(
            model=model_name or self.config.llm_model,
            temperature=self.config.llm_temperature,
            openai_api_key=self.config.openai_api_key
        )

        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        workflow = StateGraph(GraphState)

        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("grade_documents", self._grade_documents_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("rewrite", self._rewrite_node)

        workflow.set_entry_point("retrieve")

        workflow.add_edge("retrieve", "grade_documents")

        workflow.add_conditional_edges(
            "grade_documents",
            self._decide_after_grading,
            {
                "generate": "generate",
                "rewrite": "rewrite",
                "end_no_docs": END
            }
        )

        workflow.add_edge("rewrite", "retrieve")

        workflow.add_edge("generate", END)

        return workflow.compile()


    def _retrieve_node(self, state: GraphState) -> dict:
        print("[retrieve] Szukam dokumentów...")

        question = state.get("rewritten_question") or state["question"]

        documents = self.vector_store.similarity_search(question)

        print(f"   Znaleziono {len(documents)} dokumentów")

        return {
            "documents": documents,
            "attempts": state.get("attempts", 0) + 1
        }

    def _grade_documents_node(self, state: GraphState) -> dict:
        print("[grade_documents] Oceniam jakość dokumentów...")

        documents = state["documents"]
        question = state["question"]

        if not documents:
            print("   Brak dokumentów do oceny")
            return {"grade": "poor"}

        relevant_docs = []

        grader = self.llm.with_structured_output(GradeDocuments)

        for doc in documents:
            prompt = self.GRADE_PROMPT.format(
                document=doc.page_content[:1000],
                question=question
            )

            try:
                result = grader.invoke(prompt)
                if result.grade == "relevant":
                    relevant_docs.append(doc)
                    print(f"   Relevant: {doc.metadata.get('source', 'unknown')[:30]}...")
                else:
                    print(f"   Nie relevant: {doc.metadata.get('source', 'unknown')[:30]}...")
            except Exception as e:
                relevant_docs.append(doc)
                print(f"   Błąd oceny, zachowuję dokument: {e}")

        grade = "good" if len(relevant_docs) >= 1 else "poor"
        print(f"   Ocena: {grade} ({len(relevant_docs)}/{len(documents)} relevantnych)")

        return {
            "documents": relevant_docs,
            "grade": grade
        }

    def _generate_node(self, state: GraphState) -> dict:
        print(" [generate] Generuję odpowiedź...")

        question = state["question"]
        documents = state["documents"]

        context = "\n\n---\n\n".join(
            f"[Źródło: {doc.metadata.get('source', 'nieznane')}]\n{doc.page_content}"
            for doc in documents
        )

        # Wygeneruj odpowiedź
        prompt = self.GENERATE_PROMPT.format(context=context, question=question)
        response = self.llm.invoke(prompt)
        generation = response.content

        return {"generation": generation}

    def _rewrite_node(self, state: GraphState) -> dict:
        print(" [rewrite] Przeformułowuję pytanie...")

        question = state["question"]

        # Reforming question using structured output
        rewriter = self.llm.with_structured_output(RewrittenQuestion)
        prompt = self.REWRITE_PROMPT.format(question=question)

        try:
            result = rewriter.invoke(prompt)
            rewritten = result.question
        except Exception as e:
            print(f"Error during rewriting: {e}")
            rewritten = f"{question} cyberbezpieczeństwo OWASP podatność"

        print(f"   Nowe pytanie: {rewritten}")

        return {"rewritten_question": rewritten}

    def _decide_after_grading(self, state: GraphState) -> Literal["generate", "rewrite", "end_no_docs"]:
        grade = state.get("grade", "poor")
        attempts = state.get("attempts", 1)

        if grade == "good":
            return "generate"
        elif attempts >= self.MAX_ATTEMPTS:
            print(f"  Osiągnięto limit prób ({self.MAX_ATTEMPTS})")
            return "end_no_docs"
        else:
            return "rewrite"

    def ask(self, question: str) -> AgentResponse:
        if not self.graph:
            raise ValueError("Graph has not been initialized")

        initial_state: GraphState = {
            "question": question,
            "rewritten_question": "",
            "documents": [],
            "generation": "",
            "attempts": 0,
            "grade": ""
        }

        print(f"Pytanie: {question}")

        final_state = self.graph.invoke(initial_state)

        sources = list(set(
            doc.metadata.get("source", "unknown")
            for doc in final_state.get("documents", [])
        ))

        answer = final_state.get("generation", "")
        if not answer and final_state.get("attempts", 0) >= self.MAX_ATTEMPTS:
            answer = "Przepraszam, nie udało mi się znaleźć odpowiednich informacji w dokumentacji."

        return AgentResponse(
            answer=answer,
            sources=sources,
            question=question,
            rewritten_question=final_state.get("rewritten_question"),
            attempts=final_state.get("attempts", 1),
            documents_found=len(final_state.get("documents", []))
        )

    def get_graph_visualization(self) -> str:
        return """
```mermaid
graph TD
    A[START] --> B[retrieve]
    B --> C[grade_documents]
    C -->|good| D[generate]
    C -->|poor & attempts < 3| E[rewrite]
    C -->|poor & attempts >= 3| F[END - no docs]
    E --> B
    D --> G[END]
```
"""


class RAGAgentWithGuardrails(RAGAgent):
    MIN_ANSWER_LENGTH = 50
    MAX_ANSWER_LENGTH = 2000

    def _validate_response(self, response: str, context: str) -> tuple[bool, str]:
        if len(response) < self.MIN_ANSWER_LENGTH:
            return False, "Odpowiedź zbyt krótka"

        if len(response) > self.MAX_ANSWER_LENGTH:
            return False, "Odpowiedź zbyt długa"

        forbidden_phrases = [
            "jako AI nie mogę",
            "nie mam dostępu",
            "moja wiedza kończy się",
            "nie jestem w stanie"
        ]

        for phrase in forbidden_phrases:
            if phrase.lower() in response.lower():
                return False, f"Odpowiedź zawiera zabronioną frazę: {phrase}"

        if "nie znalazłem" in response.lower() and len(context) > 100:
            return False, "Odpowiedź twierdzi że nie znaleziono info mimo dostępnego kontekstu"

        return True, "OK"

    def _generate_node(self, state: GraphState) -> dict:
        result = super()._generate_node(state)

        generation = result.get("generation", "")
        context = "\n".join(doc.page_content for doc in state.get("documents", []))

        is_valid, reason = self._validate_response(generation, context)

        if not is_valid:
            print(f"Guardrail: {reason}")
            # Retry z bardziej szczegółowym promptem
            retry_prompt = f"""Poprzednia odpowiedź była niewystarczająca ({reason}).
            
Proszę odpowiedz ponownie na pytanie, bazując TYLKO na poniższym kontekście.
Podaj konkretne informacje i przykłady.

Kontekst:
{context}

Pytanie: {state['question']}

Odpowiedź (konkretna i pomocna):"""

            response = self.llm.invoke(retry_prompt)
            result["generation"] = response.content
        
        return result


if __name__ == "__main__":
    try:
        from .data_loader import DocumentLoader
        from .vector_store import VectorStore
        
        # Przygotuj dane
        print("Loading documents...")
        loader = DocumentLoader()
        docs = loader.load_and_split()
        
        print("Creating vector store...")
        store = VectorStore()
        store.add_documents(docs)
        
        print("Initializing agent...")
        agent = RAGAgent(store)

        print(agent.get_graph_visualization())

        questions = [
            "Co to jest SQL Injection?",
            "Jak zabezpieczyć aplikację przed XSS?",
            "Czym jest CSRF i jak go wykryć?"
        ]
        
        for question in questions:
            response = agent.ask(question)
            print(f"\nOdpowiedź:\n{response.answer}")
            print(f"\nŹródła: {response.sources}")
            print(f"Próby: {response.attempts}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
