"""Split plain-text policy documents at their numbered section headings."""

import re
from itertools import pairwise

from opsmind.ingestion.loader import document_classification, text_sha256
from opsmind.models import Chunk, Document

# A heading is a line that starts with a number, a dot and a space: "2. Annual entitlement".
HEADING_PATTERN = re.compile(r"^\d+\. [^\n]+", flags=re.MULTILINE)
HEADER_SECTION = "Document header"


def chunk_by_section(document: Document) -> list[Chunk]:
    """Return one chunk per numbered section, in document order.

    Every character is kept: joining the chunk texts reproduces the document
    exactly. Text before the first heading becomes a "Document header" chunk.
    Offsets are start-inclusive and end-exclusive, like Python slices.
    """
    text = document.text
    if not text.strip():
        raise ValueError(f"Document {document.document_id!r} is empty.")

    labels = {match.start(): match.group().strip() for match in HEADING_PATTERN.finditer(text)}
    classification = document_classification(document)
    source_sha256 = text_sha256(text)
    boundaries = sorted({0, len(text), *labels})

    return [
        Chunk(
            chunk_id=f"{document.document_id}:{document.version}:{index}",
            document_id=document.document_id,
            version=document.version,
            section=labels.get(start, HEADER_SECTION),
            chunk_index=index,
            start_char=start,
            end_char=end,
            text=text[start:end],
            title=document.title,
            classification=classification,
            source_path=document.source_path,
            source_sha256=source_sha256,
        )
        for index, (start, end) in enumerate(pairwise(boundaries))
    ]
