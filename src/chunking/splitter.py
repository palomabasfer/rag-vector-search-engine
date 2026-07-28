from typing import List, Dict, Any


class DocumentChunk:
    """Represents a text chunk with positional metadata."""

    def __init__(self, text: str, chunk_id: int, source_doc: str, metadata: Dict[str, Any] = None):
        self.text = text
        self.chunk_id = chunk_id
        self.source_doc = source_doc
        self.metadata = metadata or {}

    def __repr__(self):
        return f"<DocumentChunk id={self.chunk_id} len={len(self.text)} source='{self.source_doc}'>"


class RecursiveTextSplitter:
    """Splits large text documents into overlapping semantic chunks."""

    def __init__(self, chunk_size: int = 200, chunk_overlap: int = 40):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str, source_doc: str = "document.txt") -> List[DocumentChunk]:
        words = text.split()
        chunks = []
        chunk_id = 0
        i = 0

        while i < len(words):
            # Target window in words (approx 5 chars per word)
            target_word_count = max(1, self.chunk_size // 5)
            overlap_word_count = max(0, self.chunk_overlap // 5)

            chunk_words = words[i : i + target_word_count]
            chunk_text = " ".join(chunk_words)

            chunks.append(
                DocumentChunk(
                    text=chunk_text,
                    chunk_id=chunk_id,
                    source_doc=source_doc,
                    metadata={"word_start": i, "word_end": i + len(chunk_words)},
                )
            )

            chunk_id += 1
            i += target_word_count - overlap_word_count
            if target_word_count <= overlap_word_count:
                i += 1

        return chunks
