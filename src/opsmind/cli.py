"""Command-line tool for OpsMind.

``opsmind index`` builds the search index, ``opsmind search`` shows matching
passages, ``opsmind ask`` writes one cited answer, and ``opsmind chat`` keeps
everything loaded so that follow-up questions start immediately.
"""

import argparse
import sys
import textwrap
from collections.abc import Callable
from time import perf_counter

from opsmind.config import Settings, get_settings
from opsmind.models import SearchHit

STATUS_NOTES = {
    "answered": "cites only sources it was given; check the facts against them",
    "not_covered": "the model found no answer in the sources",
    "no_sources": "the search found no passages, so the model was not asked",
    "uncited": "WARNING: the answer cites no sources; do not rely on it",
    "unknown_citation": "WARNING: the answer cites a source it was never given",
    "cut_off": "WARNING: the answer hit the length limit and may be incomplete",
}
INDENT = "    "


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="opsmind", description="Search internal policy documents."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Rebuild the search index from the documents folder.")
    search = commands.add_parser("search", help="Show the passages most similar to a question.")
    search.add_argument("question", help="The question, in quotes.")
    search.add_argument("--top-k", type=int, help="How many passages to show.")
    ask = commands.add_parser("ask", help="Answer one question from the documents, with citations.")
    ask.add_argument("question", help="The question, in quotes.")
    ask.add_argument("--top-k", type=int, help="How many passages to give the model.")
    chat = commands.add_parser(
        "chat", help="Ask several questions; models stay loaded between them."
    )
    chat.add_argument("--top-k", type=int, help="How many passages to give the model.")
    args = parser.parse_args(argv)

    from opsmind.generation.base import GenerationError

    settings = get_settings()
    try:
        if args.command == "index":
            return run_index(settings)
        top_k = args.top_k or settings.top_k
        if args.command == "search":
            return run_search(settings, args.question, top_k)
        if args.command == "ask":
            return run_ask(settings, args.question, top_k)
        return run_chat(settings, top_k)
    except (ValueError, FileNotFoundError, NotADirectoryError, GenerationError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def run_index(settings: Settings) -> int:
    # Imported here so that `opsmind --help` stays fast; these load ML libraries.
    from opsmind.retrieval.chroma_store import delete_collection
    from opsmind.retrieval.embeddings import MODEL_NAME, Embedder
    from opsmind.retrieval.retriever import build_index

    print(f"Loading embedding model {MODEL_NAME} ...")
    embedder = Embedder.load(settings.model_cache_dir)
    if delete_collection(settings.index_dir, settings.collection_name):
        print(f"Removed the previous index '{settings.collection_name}'.")
    report = build_index(settings.documents_dir, open_store(settings), embedder)
    print(
        f"Indexed {report.chunks} sections from {report.documents} document(s) "
        f"in {settings.documents_dir} into {settings.index_dir}."
    )
    return 0


def run_search(settings: Settings, question: str, top_k: int) -> int:
    from opsmind.retrieval.embeddings import Embedder
    from opsmind.retrieval.retriever import Retriever

    store = open_store(settings)
    if len(store) == 0:
        print("The index is empty. Build it first with: opsmind index", file=sys.stderr)
        return 1
    hits = Retriever(store, Embedder.load(settings.model_cache_dir)).search(question, top_k=top_k)
    print(f"Question: {question}\n")
    for hit in hits:
        print(format_hit(hit))
    print("Scores show similarity to the question, not whether a passage answers it.")
    return 0


def run_ask(settings: Settings, question: str, top_k: int) -> int:
    loaded = load_answer_service(settings, top_k)
    if loaded is None:
        return 1
    service, generator = loaded
    try:
        ask_and_print(service, question)
    finally:
        generator.close()
    return 0


def run_chat(settings: Settings, top_k: int, read_line: Callable[[str], str] = input) -> int:
    from opsmind.generation.base import GenerationError

    print("Loading the search model and the answer model (only once) ...")
    loaded = load_answer_service(settings, top_k)
    if loaded is None:
        return 1
    service, generator = loaded
    try:
        generator.preload()
        print(f"Ready ({settings.ollama_model}). Type a question; an empty line ends the chat.")
        while True:
            try:
                question = read_line("\nQuestion> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() in {"", "exit", "quit"}:
                break
            try:
                ask_and_print(service, question, echo_question=False)
            except (ValueError, GenerationError) as error:
                print(f"Error: {error}", file=sys.stderr)
    finally:
        generator.close()
    return 0


def load_answer_service(settings: Settings, top_k: int):
    """Open the index and load both models. Returns None if the index is empty."""
    from opsmind.generation.answer import AnswerService
    from opsmind.generation.ollama import OllamaGenerator
    from opsmind.retrieval.embeddings import Embedder
    from opsmind.retrieval.retriever import Retriever

    store = open_store(settings)
    if len(store) == 0:
        print("The index is empty. Build it first with: opsmind index", file=sys.stderr)
        return None
    embedder = Embedder.load(settings.model_cache_dir)
    embedder.encode_one("warm-up")  # the first encoding is slow; do it before any question
    generator = OllamaGenerator(
        settings.ollama_model,
        base_url=settings.ollama_url,
        context_tokens=settings.ollama_context_tokens,
        timeout_seconds=settings.ollama_timeout_seconds,
        keep_alive=settings.ollama_keep_alive,
    )
    service = AnswerService(
        Retriever(store, embedder), generator, top_k=top_k, max_tokens=settings.answer_max_tokens
    )
    return service, generator


def ask_and_print(service, question: str, *, echo_question: bool = True) -> None:
    """Answer one question, printing the answer word by word as the model writes it."""
    started = perf_counter()
    first_text_at: list[float] = []

    def show(piece: str) -> None:
        if not first_text_at:
            first_text_at.append(perf_counter() - started)
        print(piece.replace("\n", "\n" + INDENT), end="", flush=True)

    if echo_question:
        print(f"Question: {question}\n")
    print(f"Answer:\n{INDENT}", end="", flush=True)
    answer = service.answer(question, on_text=show)
    total = perf_counter() - started
    if answer.generation is None:
        print(answer.text, end="")
    print("\n")

    print(f"Status: {answer.status.value} ({STATUS_NOTES[answer.status.value]})")
    if answer.generation is not None:
        g = answer.generation
        first = f"first words after {first_text_at[0]:.1f} s | " if first_text_at else ""
        print(
            f"Time: {total:.1f} s in total | {first}model: loading {g.load_seconds:.1f} s, "
            f"reading {g.prompt_tokens} tokens {g.prompt_seconds:.1f} s, "
            f"writing {g.output_tokens} tokens {g.output_seconds:.1f} s ({g.model})"
        )
    print("\nSources given to the model:")
    for source in answer.sources:
        mark = "cited" if source.label in answer.cited_labels else "not cited"
        print(format_hit(source.hit, label=f"{source.label}, {mark}"))


def open_store(settings: Settings):
    from opsmind.retrieval.chroma_store import ChromaVectorStore
    from opsmind.retrieval.embeddings import MODEL_NAME, MODEL_REVISION

    return ChromaVectorStore(
        settings.index_dir,
        embedding_model=MODEL_NAME,
        embedding_revision=MODEL_REVISION,
        collection_name=settings.collection_name,
    )


def format_hit(hit: SearchHit, *, label: str | None = None) -> str:
    chunk = hit.chunk
    header = (
        f"[{label or hit.rank}] score {hit.score:.3f} | {chunk.document_id} v{chunk.version} "
        f"| {chunk.section}"
    )
    body = textwrap.indent(chunk.text.strip(), INDENT)
    return f"{header}\n{body}\n"


if __name__ == "__main__":
    raise SystemExit(main())
