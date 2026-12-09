"""Show that the hosted-model guard checks the documents folder, not the index.

Indexes a document from data/private with the local backend, then configures the hosted
backend with documents_dir=data/sample. No request is sent anywhere.

Usage: OPSMIND_LLM_API_KEY=dummy python evals/analysis/private_guard_bypass.py
"""

import shutil
import tempfile
from pathlib import Path

from opsmind import cli
from opsmind.config import Settings
from opsmind.retrieval.embeddings import Embedder
from opsmind.retrieval.retriever import Retriever


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    try:
        private = tmp / "data" / "private"
        private.mkdir(parents=True)
        (private / "salaries.txt").write_text(
            "1. Salaries\nCONFIDENTIAL: CEO salary EUR 900,000.\n"
        )
        (private / "salaries.meta.json").write_text(
            '{"document_id": "HR-SAL", "title": "Salary bands", "version": "1"}'
        )
        common = {"index_dir": tmp / "index", "collection_name": "demo", "_env_file": None}
        cli.run_index(Settings(documents_dir=private, answer_backend="ollama", **common))
        hosted = Settings(
            documents_dir=Path("data/sample"), answer_backend="openai_compatible", **common
        )
        generator = cli.make_generator(hosted)  # raises only if the guard works
        print("make_generator accepted the hosted backend:", type(generator).__name__)
        hits = Retriever(cli.open_store(hosted), Embedder.load()).search("CEO salary?", top_k=1)
        print("passage that would be sent:", hits[0].chunk.document_id, hits[0].chunk.text.strip())
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
