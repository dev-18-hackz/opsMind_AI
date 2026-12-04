"""Command-line tool: ``opsmind index`` builds the search index, ``opsmind search`` queries it."""

import argparse
import sys
import textwrap

from opsmind.config import Settings, get_settings
from opsmind.models import SearchHit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="opsmind", description="Search internal policy documents."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Rebuild the search index from the documents folder.")
    search = commands.add_parser("search", help="Show the passages most similar to a question.")
    search.add_argument("question", help="The question, in quotes.")
    search.add_argument("--top-k", type=int, help="How many passages to show.")
    args = parser.parse_args(argv)

    settings = get_settings()
    try:
        if args.command == "index":
            return run_index(settings)
        return run_search(settings, args.question, args.top_k or settings.top_k)
    except (ValueError, FileNotFoundError, NotADirectoryError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def run_index(settings: Settings) -> int:
    # Imported here so that `opsmind --help` stays fast; these load ML libraries.
    from opsmind.retrieval.chroma_store import ChromaVectorStore, delete_collection
    from opsmind.retrieval.embeddings import MODEL_NAME, MODEL_REVISION, Embedder
    from opsmind.retrieval.retriever import build_index

    print(f"Loading embedding model {MODEL_NAME} ...")
    embedder = Embedder.load(settings.model_cache_dir)
    if delete_collection(settings.index_dir, settings.collection_name):
        print(f"Removed the previous index '{settings.collection_name}'.")
    store = ChromaVectorStore(
        settings.index_dir,
        embedding_model=MODEL_NAME,
        embedding_revision=MODEL_REVISION,
        collection_name=settings.collection_name,
    )
    report = build_index(settings.documents_dir, store, embedder)
    print(
        f"Indexed {report.chunks} sections from {report.documents} document(s) "
        f"in {settings.documents_dir} into {settings.index_dir}."
    )
    return 0


def run_search(settings: Settings, question: str, top_k: int) -> int:
    from opsmind.retrieval.chroma_store import ChromaVectorStore
    from opsmind.retrieval.embeddings import MODEL_NAME, MODEL_REVISION, Embedder
    from opsmind.retrieval.retriever import Retriever

    store = ChromaVectorStore(
        settings.index_dir,
        embedding_model=MODEL_NAME,
        embedding_revision=MODEL_REVISION,
        collection_name=settings.collection_name,
    )
    if len(store) == 0:
        print("The index is empty. Build it first with: opsmind index", file=sys.stderr)
        return 1
    hits = Retriever(store, Embedder.load(settings.model_cache_dir)).search(question, top_k=top_k)
    print(f"Question: {question}\n")
    for hit in hits:
        print(format_hit(hit))
    print("Scores show similarity to the question, not whether a passage answers it.")
    return 0


def format_hit(hit: SearchHit) -> str:
    chunk = hit.chunk
    header = (
        f"[{hit.rank}] score {hit.score:.3f} | {chunk.document_id} v{chunk.version} "
        f"| {chunk.section}"
    )
    body = textwrap.indent(chunk.text.strip(), "    ")
    return f"{header}\n{body}\n"


if __name__ == "__main__":
    raise SystemExit(main())
