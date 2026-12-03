
from pathlib import Path
from pypdf import PdfReader

from chunker import split_text_into_chunks
from embedding_service import create_embeddings, get_model
from retriever import retrieve_relevant_chunks
from llm_service import generate_answer


def main():

    # STEP 1: Locate PDF
    file_path = Path("company_policy.pdf")

    if not file_path.exists():
        print("Error: PDF file not found.")
        return

    # STEP 2: Read PDF
    pdf_reader = PdfReader(file_path)

    document_text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text() or ""
        document_text += page_text + "\n"

    if not document_text.strip():
        print("Error: No readable text found.")
        return

    print("\nPDF successfully loaded!")
    print("Number of pages:", len(pdf_reader.pages))

    # STEP 3: Divide text into chunks
    chunks = split_text_into_chunks(document_text)

    print("Document divided into", len(chunks), "chunks.")

    # STEP 4: Create embeddings
    print("\nCreating embeddings...")

    embeddings = create_embeddings(chunks)

    print("Embeddings successfully created!")

    # STEP 5: Get embedding model
    model = get_model()

    # STEP 6: Start question-answering loop
    print("\nDocument Question Answering System Ready!")
    print("Type 'exit' to close the application.")

    while True:

        question = input("\nEnter your question: ").strip()

        if question.lower() == "exit":
            print("Application closed.")
            break

        if not question:
            print("Please enter a question.")
            continue

        # STEP 7: Retrieve top 3 relevant chunks
        retrieved_chunks = retrieve_relevant_chunks(
            question,
            chunks,
            embeddings,
            model,
            top_k=3
        )

        # STEP 8: Generate answer using Ollama
        print("\nGenerating answer...")

        answer = generate_answer(
            question,
            retrieved_chunks
        )

        # STEP 9: Display only the final answer
        print("\nAI ANSWER:")
        print(answer)


if __name__ == "__main__":
    main()
