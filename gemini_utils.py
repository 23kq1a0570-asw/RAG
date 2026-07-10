# gemini_utils.py

import logging
import google.generativeai as genai

from config import (
    GEMINI_API_KEY,
    GENERATION_MODEL,
    GEMINI_EMBED_MODEL,
    TEMPERATURE,
    TOP_P,
    TOP_K,
    MAX_OUTPUT_TOKENS,
)

# --------------------------------------------------
# Configure Gemini
# --------------------------------------------------

genai.configure(api_key=GEMINI_API_KEY)

logger = logging.getLogger(__name__)

# --------------------------------------------------
# Gemini Text Generation
# --------------------------------------------------

def generate_response(prompt: str) -> str:
    """
    Generate answer using Gemini.
    """

    try:
        model = genai.GenerativeModel(GENERATION_MODEL)

        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "top_k": TOP_K,
                "max_output_tokens": MAX_OUTPUT_TOKENS,
            }
        )

        if hasattr(response, "text"):
            return response.text

        return "No response generated."

    except Exception as e:
        logger.error(f"Gemini generation error: {e}")
        raise Exception(f"Gemini generation failed: {e}")


# --------------------------------------------------
# Gemini Embeddings
# --------------------------------------------------

def get_embedding(text: str):
    """
    Generate embedding for a single text.
    """

    try:
        result = genai.embed_content(
            model=GEMINI_EMBED_MODEL,
            content=text,
            task_type="retrieval_document"
        )

        return result["embedding"]

    except Exception as e:
        logger.error(f"Embedding error: {e}")
        raise Exception(f"Embedding failed: {e}")


# --------------------------------------------------
# Batch Embeddings
# --------------------------------------------------

def get_batch_embeddings(
    texts: list,
    batch_size: int = 20
):
    """
    Generate embeddings in batches.
    """

    all_embeddings = []

    try:

        for i in range(0, len(texts), batch_size):

            batch = texts[i:i + batch_size]

            result = genai.embed_content(
                model=GEMINI_EMBED_MODEL,
                content=batch,
                task_type="retrieval_document"
            )

            embeddings = result["embedding"]

            # Normalize single result
            if (
                len(batch) == 1
                and embeddings
                and not isinstance(embeddings[0], list)
            ):
                embeddings = [embeddings]

            all_embeddings.extend(embeddings)

        return all_embeddings

    except Exception as e:
        logger.error(f"Batch embedding error: {e}")
        raise Exception(f"Batch embedding failed: {e}")


# --------------------------------------------------
# Build RAG Prompt
# --------------------------------------------------

def build_rag_prompt(
    question: str,
    document_context: str,
    history_context: str = ""
):
    """
    Construct final prompt sent to Gemini.
    """

    prompt = f"""
You are an intelligent AI assistant.

Use the provided document context and
conversation history to answer accurately.

==================================================
DOCUMENT CONTEXT
==================================================

{document_context}

==================================================
CHAT HISTORY
==================================================

{history_context}

==================================================
QUESTION
==================================================

{question}

==================================================
INSTRUCTIONS
==================================================

1. Answer only from the provided context.
2. If context is partial, mention that.
3. Be clear and detailed.
4. Use bullet points when helpful.
5. If a summary is requested, provide a concise summary.
6. If the answer is not available, say so politely.

==================================================
ANSWER
==================================================
"""

    return prompt


# --------------------------------------------------
# Test Function
# --------------------------------------------------

if __name__ == "__main__":

    try:

        response = generate_response(
            "Explain Retrieval Augmented Generation in 100 words."
        )

        print("\nGemini Response:\n")
        print(response)

    except Exception as e:
        print(e)