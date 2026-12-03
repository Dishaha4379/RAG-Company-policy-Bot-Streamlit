
import numpy as np
from embedding_service import create_query_embedding


def retrieve_relevant_chunks(question, chunks, embeddings, top_k=3):

    # Convert the question into an embedding using Ollama
    question_embedding = create_query_embedding(question)

    # Convert document embeddings into a NumPy array
    document_embeddings = np.array(embeddings)

    question_embedding = np.array(question_embedding)

    # Calculate cosine similarity between question and each chunk
    denominator = (
        np.linalg.norm(document_embeddings, axis=1)
        * np.linalg.norm(question_embedding)
    )

    similarities = np.dot(
        document_embeddings,
        question_embedding
    ) / np.maximum(denominator, 1e-12)

    # Select the chunks with the highest similarity scores
    top_indices = np.argsort(similarities)[::-1][:min(top_k, len(chunks))]

    retrieved_chunks = []

    for index in top_indices:

        retrieved_chunks.append(
            (chunks[index], float(similarities[index]))
        )

    return retrieved_chunks
