
import ollama


def create_embeddings(chunks):

    print("\nGenerating document embeddings using Ollama...")

    response = ollama.embed(
        model="nomic-embed-text",
        input=chunks,
        keep_alive="10m"
    )

    embeddings = response["embeddings"]

    print("Document embeddings generated successfully!")
    print("Total vectors:", len(embeddings))
    print("Dimensions:", len(embeddings[0]))

    return embeddings


def create_query_embedding(question):

    response = ollama.embed(
        model="nomic-embed-text",
        input=question,
        keep_alive="10m"
    )

    return response["embeddings"][0]
