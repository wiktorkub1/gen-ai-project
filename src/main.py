import argparse
import sys
from pathlib import Path

from .config import Config, get_config
from .data_loader import DocumentLoader
from .data_analyzer import DataAnalyzer
from .vector_store import VectorStore
from .rag_agent import RAGAgent
from .evaluator import Evaluator

def setup_index(config: Config) -> VectorStore:
    print("📚 INDEKSOWANIE DOKUMENTÓW")

    loader = DocumentLoader(config)
    documents = loader.load_and_split()

    analyzer = DataAnalyzer(config)
    report = analyzer.generate_report(documents)
    print(report)

    store = VectorStore(config)
    store.add_documents(documents)

    stats = store.get_collection_stats()
    print(f"\nVectorStore ready: {stats}")
    
    return store


def interactive_mode(agent: RAGAgent):
    print("\n" + "="*60)
    print("RAG CHATBOT - Tryb interaktywny")
    print("="*60)
    print("Wpisz pytanie lub 'quit' aby zakończyć.\n")
    
    while True:
        try:
            question = input("Ty: ").strip()
            
            if not question:
                continue
            
            if question.lower() in ("quit", "exit", "q", "koniec"):
                print("\nDo zobaczenia!")
                break

            response = agent.ask(question)

            print(f"\n==Bot: {response.answer}")
            
            if response.sources:
                print(f"\nŹródła: {', '.join(response.sources)}")
            
            if response.rewritten_question and response.rewritten_question != question:
                print(f"(Przeformułowane: {response.rewritten_question})")
            
            print()
            
        except KeyboardInterrupt:
            print("\n\nPrzerwano. Do zobaczenia!")
            break
        except Exception as e:
            print(f"\nBłąd: {e}\n")


def evaluation_mode(agent: RAGAgent, config: Config):
    print("\n" + "="*60)
    print("TRYB EWALUACJI")
    print("="*60)
    
    evaluator = Evaluator(config)

    test_cases_path = Path("tests/test_cases.json")
    
    if not test_cases_path.exists():
        print("  Brak pliku test_cases.json, używam przykładowych przypadków...")
        from .evaluator import SAMPLE_TEST_CASES
        test_cases = SAMPLE_TEST_CASES
    else:
        test_cases = evaluator.load_test_cases(str(test_cases_path))
    
    print(f" Załadowano {len(test_cases)} przypadków testowych\n")

    summary = evaluator.evaluate_all(agent, test_cases)

    report = evaluator.generate_report(summary)
    print(report)

    results_path = Path("docs/evaluation_results.json")
    results_path.parent.mkdir(exist_ok=True)
    evaluator.save_results(summary, str(results_path))


def main():
    parser = argparse.ArgumentParser(
        description="RAG Chatbot - Projekt zaliczeniowy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Przykłady użycia:
  python -m src.main              Tryb interaktywny (chatbot)
  python -m src.main --evaluate   Przeprowadź ewaluację
  python -m src.main --index      Tylko indeksowanie dokumentów
  python -m src.main --analyze    Analiza statystyczna danych
        """
    )
    
    parser.add_argument(
        "--evaluate", "-e",
        action="store_true",
        help="Uruchom tryb ewaluacji"
    )
    
    parser.add_argument(
        "--index", "-i",
        action="store_true",
        help="Tylko indeksowanie dokumentów"
    )
    
    parser.add_argument(
        "--analyze", "-a",
        action="store_true",
        help="Tylko analiza statystyczna danych"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Nazwa modelu LLM (domyślnie z .env)"
    )
    
    args = parser.parse_args()
    
    try:
        config = get_config()
        print(f"  Konfiguracja: {config.llm_model}")

        if args.analyze:
            loader = DocumentLoader(config)
            docs = loader.load_and_split()
            analyzer = DataAnalyzer(config)
            print(analyzer.generate_report(docs))

            plots_path = Path("docs/analysis_plots.png")
            analyzer.plot_distributions(docs, save_path=plots_path)
            return

        store = setup_index(config)

        if args.index:
            print("\nIndeksowanie zakończone!")
            return

        print("\nInicjalizacja agenta RAG...")
        agent = RAGAgent(store, config, model_name=args.model)

        if args.evaluate:
            evaluation_mode(agent, config)
            return

        interactive_mode(agent)
        
    except FileNotFoundError as e:
        print(f"\n Błąd: {e}")
        print(" Uruchom najpierw: python src/download_data.py")
        sys.exit(1)
    except ValueError as e:
        print(f"\n Błąd konfiguracji: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n Nieoczekiwany błąd: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
