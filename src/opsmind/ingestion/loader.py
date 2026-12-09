"""Load plain-text documents together with their metadata files.

Each document ``policy.txt`` needs a neighbour ``policy.meta.json`` holding its
identity (``document_id``, ``title``, ``version``) and any other details as
strings, for example ``effective_date`` or ``owner``.
"""

import hashlib
import json
from pathlib import Path

from opsmind.models import Document

REQUIRED_FIELDS = ("document_id", "title", "version")
# Optional metadata field "status". A document without it counts as current.
STATUSES = ("current", "superseded")
# Optional metadata field "classification": who may see the text. Without it a document is
# "unclassified": usable with a local model, never sent to a model outside this machine.
CLASSIFICATIONS = ("public", "synthetic", "internal", "private")
UNCLASSIFIED = "unclassified"


def metadata_path_for(text_path: Path) -> Path:
    """Return the metadata file for a document: ``policy.txt`` -> ``policy.meta.json``."""
    return text_path.with_name(f"{text_path.stem}.meta.json")


def load_document(text_path: Path) -> Document:
    """Read one document and its metadata, rejecting incomplete metadata."""
    meta_path = metadata_path_for(text_path)
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"{text_path.name} has no metadata file; expected {meta_path.name}."
        )

    # utf-8-sig also accepts files saved with a byte-order mark by some Windows editors.
    metadata = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    if not isinstance(metadata, dict):
        raise ValueError(f"{meta_path.name} must contain a JSON object.")

    missing = [
        name
        for name in REQUIRED_FIELDS
        if not isinstance(metadata.get(name), str) or not metadata[name].strip()
    ]
    if missing:
        raise ValueError(f"{meta_path.name} is missing required fields: {', '.join(missing)}.")

    extra = {key: value for key, value in metadata.items() if key not in REQUIRED_FIELDS}
    not_text = sorted(key for key, value in extra.items() if not isinstance(value, str))
    if not_text:
        raise ValueError(f"{meta_path.name}: these values must be strings: {', '.join(not_text)}.")
    if "classification" in extra and extra["classification"] not in CLASSIFICATIONS:
        raise ValueError(
            f"{meta_path.name}: classification must be one of {', '.join(CLASSIFICATIONS)}, "
            f"not {extra['classification']!r}."
        )

    return Document(
        document_id=metadata["document_id"],
        title=metadata["title"],
        version=metadata["version"],
        source=text_path.name,
        text=text_path.read_text(encoding="utf-8-sig"),
        metadata=extra,
        source_path=str(text_path.resolve()),
    )


def document_classification(document: Document) -> str:
    """The document's classification, or ``unclassified`` when its metadata has none."""
    return document.metadata.get("classification", UNCLASSIFIED)


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_directory(directory: Path) -> list[Document]:
    """Load every ``.txt`` document in a folder, in file-name order.

    Two files claiming the same document ID and version are rejected, because
    their chunk IDs would collide in the search index.
    """
    if not directory.is_dir():
        raise NotADirectoryError(f"Document folder not found: {directory}")

    documents = [load_document(path) for path in sorted(directory.glob("*.txt"))]
    seen: dict[tuple[str, str], str] = {}
    for document in documents:
        key = (document.document_id, document.version)
        if key in seen:
            raise ValueError(
                f"{document.source} and {seen[key]} are both "
                f"{document.document_id} version {document.version}."
            )
        seen[key] = document.source
    return documents


def document_status(document: Document) -> str:
    """``current`` or ``superseded``; missing means current. Other values are rejected."""
    status = document.metadata.get("status", "current")
    if status not in STATUSES:
        raise ValueError(
            f"{document.source}: status must be one of {', '.join(STATUSES)}, not {status!r}."
        )
    return status


def select_current(documents: list[Document]) -> tuple[list[Document], list[Document]]:
    """Split documents into (current, superseded).

    Old versions must not be given to the model as if they were today's rules, so only
    current documents are indexed by default. Two current versions of the same document
    are an error: nobody could tell which one applies.
    """
    current = [d for d in documents if document_status(d) == "current"]
    superseded = [d for d in documents if document_status(d) == "superseded"]
    seen: dict[str, Document] = {}
    for document in current:
        if document.document_id in seen:
            other = seen[document.document_id]
            raise ValueError(
                f"{document.source} and {other.source} are both current versions of "
                f'{document.document_id}; mark the older one "status": "superseded".'
            )
        seen[document.document_id] = document
    return current, superseded
