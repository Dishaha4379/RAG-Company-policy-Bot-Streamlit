
import streamlit as st
import time
from pypdf import PdfReader
from io import BytesIO

from chunker import split_text_into_chunks
from embedding_service import create_embeddings
from retriever import retrieve_relevant_chunks
from llm_service import generate_answer


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Company Document AI",
    page_icon="📄",
    layout="wide"
)

st.title("Company Document AI")
st.write("Upload a PDF and ask questions about its contents.")


# --------------------------------------------------
# 2. Cached PDF processing
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def process_pdf(pdf_bytes):

    total_start = time.time()

    # Step 1: Extract PDF text
    extraction_start = time.time()

    pdf_reader = PdfReader(BytesIO(pdf_bytes))

    document_text = ""

    for page in pdf_reader.pages:
        page_text = page.extract_text() or ""
        document_text += page_text + "\n"

    extraction_time = time.time() - extraction_start

    if not document_text.strip():
        return None, None, {}

    # Step 2: Divide text into chunks
    chunking_start = time.time()

    chunks = split_text_into_chunks(document_text)

    chunking_time = time.time() - chunking_start

    # Step 3: Generate embeddings using Ollama
    embedding_start = time.time()

    embeddings = create_embeddings(chunks)

    embedding_time = time.time() - embedding_start

    total_time = time.time() - total_start

    performance = {
        "PDF extraction": round(extraction_time, 2),
        "Text chunking": round(chunking_time, 2),
        "Embedding generation": round(embedding_time, 2),
        "Total processing": round(total_time, 2)
    }

    return chunks, embeddings, performance


# --------------------------------------------------
# 3. Session state
# --------------------------------------------------

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "embeddings" not in st.session_state:
    st.session_state.embeddings = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_file" not in st.session_state:
    st.session_state.processed_file = None


# --------------------------------------------------
# 4. PDF upload
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your company PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    if st.button("Process PDF"):

        pdf_bytes = uploaded_file.getvalue()

        with st.spinner("Processing PDF..."):

            chunks, embeddings, performance = process_pdf(pdf_bytes)

            if chunks is None:

                st.error("No readable text found in this PDF.")

            else:

                st.session_state.chunks = chunks
                st.session_state.embeddings = embeddings
                st.session_state.messages = []
                st.session_state.processed_file = uploaded_file.name

                st.success("PDF processed successfully!")

                st.subheader("Processing Performance")

                for task, seconds in performance.items():
                    st.write(f"**{task}:** {seconds} seconds")


# --------------------------------------------------
# 5. Display processed document
# --------------------------------------------------

if st.session_state.chunks is not None:

    st.info(
        f"Document ready: {st.session_state.processed_file} "
        f"| {len(st.session_state.chunks)} chunks"
    )


# --------------------------------------------------
# 6. Display chat history
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])


# --------------------------------------------------
# 7. Ask questions
# --------------------------------------------------

if st.session_state.chunks is not None:

    question = st.chat_input("Ask a question about your PDF...")

    if question:

        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.write(question)

        with st.spinner("Searching document..."):

            retrieved_chunks = retrieve_relevant_chunks(
                question,
                st.session_state.chunks,
                st.session_state.embeddings,
                top_k=3
            )

        with st.chat_message("assistant"):

            with st.spinner("Generating answer..."):

                answer = generate_answer(
                    question,
                    retrieved_chunks
                )

            st.write(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

else:

    st.warning("Please upload and process a PDF before asking questions.")
