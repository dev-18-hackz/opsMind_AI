"""Department A (20 days) and B (25 days) share one cache file and ask the same question.

Usage: python evals/analysis/cache_ab.py
"""

import tempfile
from pathlib import Path

from opsmind.generation.answer import AnswerService
from opsmind.generation.base import Generation
from opsmind.generation.cache import AnswerCache
from opsmind.models import Chunk, SearchHit

QUESTION = "How many annual leave days do employees receive?"


def hit(document_id: str, text: str) -> SearchHit:
    chunk = Chunk(
        f"{document_id}:1:0",
        document_id,
        "1",
        "2. Annual entitlement",
        0,
        0,
        len(text),
        text,
        title="Annual Leave Policy",
    )
    return SearchHit(chunk, 0.8, 1)


class OneHit:
    def __init__(self, found: SearchHit) -> None:
        self.found = found

    def search(self, question: str, *, top_k: int = 3) -> list[SearchHit]:
        return [self.found]


class FakeModel:
    def generate(self, messages, max_tokens, on_text=None) -> Generation:
        days = "20" if "20 days" in messages[1].content else "25"
        return Generation(f"Employees receive {days} days.", "fake", 1, 1, 0.1, False, {})


def service(path: Path, document_id: str, days: int) -> AnswerService:
    text = f"Eligible employees receive {days} days of annual leave."
    return AnswerService(
        OneHit(hit(document_id, text)), FakeModel(), cache=AnswerCache(path, namespace="m")
    )


def main() -> None:
    path = Path(tempfile.mkdtemp()) / "answers.sqlite3"
    for name, days in (("DEPT-A", 20), ("DEPT-B", 25), ("DEPT-C", 20)):
        answer = service(path, name, days).answer(QUESTION)
        origin = "cache" if answer.from_cache else "model"
        cited = answer.sources[0].hit.chunk.document_id
        print(f"{name}: {answer.text} ({origin}; citation points to {cited})")


if __name__ == "__main__":
    main()
