Company Document AI – RAG PDF Question Answering System

A local AI-powered application that allows users to upload company policy PDF documents and ask questions about their contents.
The application uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from documents and generate answers using a locally running Large Language Model (LLM).

Features
- Upload company policy documents in PDF format.
- Extract text from PDF documents.
- Split extracted text into smaller overlapping chunks.
- Generate document embeddings using Ollama.
- Retrieve relevant text chunks using cosine similarity.
- Generate answers using the Llama 3.2 model.
- Display answers through an interactive Streamlit chat interface.
- Cache processed documents to avoid repeated embedding generation.
- Measure document processing time and LLM response performance.

Technologies Used
| Technology | Purpose |
| Python | Application development |
| Streamlit | User interface |
| Ollama | Local LLM and embedding generation |
| Llama 3.2:1b | Answer generation |
| Nomic Embed Text | Text embeddings |
| NumPy | Cosine similarity calculations |
| PyPDF | PDF text extraction |

Project Structure
company_doc_qa/
│
├── app.py                  # Streamlit application
├── chunker.py              # Splits document text into chunks
├── embedding_service.py    # Generates document and query embeddings
├── retriever.py            # Retrieves relevant document chunks
├── llm_service.py          # Generates answers using Ollama
├── main.py                 # Main Python entry point
├── company_policy.txt      # Sample policy text
├── company_policy_handbook_6_pages.pdf
├── .gitignore
└── README.md

How It Works
1. PDF Upload: The user uploads a company policy PDF.
2. Text Extraction: PyPDF extracts text from the document.
3. Text Chunking: The extracted text is divided into smaller chunks with overlap.
4. Embedding Generation: Ollama converts each chunk into a numerical vector using Nomic Embed Text.
5. Similarity Search: The user's question is converted into an embedding. NumPy calculates cosine similarity to identify the most relevant chunks.
6. Answer Generation: The retrieved chunks are passed to Llama 3.2:1b, which generates an answer based on the document context.
7. Display: Streamlit displays the answer in a chat interface.

Performance Improvements
- Replaced Sentence Transformers embeddings with Ollama embeddings to reduce model-loading overhead.
- Used NumPy for cosine similarity calculations.
- Added document processing caching with Streamlit.
- Used Ollama's `keep_alive` setting to keep models loaded between requests.
- Limited response generation tokens to reduce answer-generation time.

Future Improvements

- Add persistent chat history using SQLite.
- Support multiple PDF documents.
- Improve chunking with page-aware and semantic splitting.
- Add source citations and page numbers to
