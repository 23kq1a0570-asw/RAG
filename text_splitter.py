"""
text_splitter.py

Utility functions for splitting text into chunks for RAG.
"""

from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import CHUNK_SIZE, CHUNK_OVERLAP


class TextSplitter:
    """
    Splits text into overlapping chunks suitable for embedding.
    """

    def __init__(
        self,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    ):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "? ",
                "! ",
                " ",
                ""
            ]
        )

    def split_text(self, text: str):
        """
        Split a single text string into chunks.

        Returns:
            List[str]
        """
        if not text:
            return []

        return self.splitter.split_text(text)

    def split_documents(self, documents):
        """
        Split multiple documents.

        Parameters
        ----------
        documents : List[str]

        Returns
        -------
        List[str]
        """
        chunks = []

        for doc in documents:
            chunks.extend(self.split_text(doc))

        return chunks


def split_text(text):
    """
    Convenience function.

    Example:
        chunks = split_text(text)
    """
    splitter = TextSplitter()
    return splitter.split_text(text)


def split_documents(documents):
    """
    Convenience function.

    Example:
        chunks = split_documents(list_of_texts)
    """
    splitter = TextSplitter()
    return splitter.split_documents(documents)


if __name__ == "__main__":

    sample_text = """
    Artificial Intelligence (AI) is transforming industries worldwide.
    Large Language Models are capable of reasoning, summarization,
    translation, coding, and question answering.

    Retrieval-Augmented Generation (RAG) combines vector databases,
    embeddings, and LLMs to produce more accurate answers using
    external knowledge.
    """

    chunks = split_text(sample_text)

    print("=" * 60)

    for i, chunk in enumerate(chunks, start=1):
        print(f"Chunk {i}")
        print("-" * 60)
        print(chunk)
        print()