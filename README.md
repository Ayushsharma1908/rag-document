# 🧠 Document Q&A RAG System
> An End-to-End Retrieval-Augmented Generation (RAG) system built from scratch.

![Python](https://img.shields.io/badge/Python-3.14-blue)
![Flask](https://img.shields.io/badge/Flask-3.0.3-lightgrey)
![Gemini](https://img.shields.io/badge/Google_Gemini-Flash-orange)
![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-Local-green)

A portfolio project demonstrating the core mechanics of Retrieval-Augmented Generation. Instead of relying on a heavy "black-box" vector database like Pinecone or ChromaDB, this project implements a **custom, math-driven vector store** using pure `numpy` cosine similarity. 

This ensures a deep understanding of how embeddings and vector search actually work under the hood!

## 📸 See it in action
*(**Note to Shubham:** Create a folder called `assets` in this project, save your working screenshot inside it as `demo.png`, and it will appear here!)*

![RAG System Demo](assets/demo.png)

## ✨ Features
- **PDF Ingestion & Chunking**: Automatically extracts text from uploaded PDFs and chunks them using a sliding window approach to preserve context.
- **Local Embedding**: Uses `sentence-transformers` (`all-MiniLM-L6-v2`) to convert text chunks into high-dimensional vector representations locally, saving API costs.
- **Custom Vector Search**: Bypasses heavy ML libraries by calculating Cosine Similarity using pure `numpy` math to retrieve the most relevant chunks.
- **LLM Grounding**: Passes retrieved chunks to the Google Gemini API to generate accurate, context-aware answers.
- **Source Citations**: The frontend transparently displays exactly which chunks of the document were used to generate the answer.

## 🛠️ Tech Stack
- **Backend**: Python, Flask
- **Vector Math**: Numpy
- **Embeddings**: `sentence-transformers`
- **Generation**: Google Gemini API (`gemini-flash-latest`)
- **Frontend**: Vanilla HTML / CSS / JavaScript

## 🚀 How to Run Locally

1. **Clone the repository**
```bash
git clone https://github.com/ShubhamSharma025/rag-document-qa.git
cd rag-document-qa
```

2. **Install Dependencies**
```bash
pip install -r requirements.txt
```

3. **Set your API Key**
```powershell
# Windows (PowerShell)
$env:GEMINI_API_KEY="your_google_ai_studio_key"

# Mac/Linux
export GEMINI_API_KEY="your_google_ai_studio_key"
```

4. **Run the App**
```bash
python app.py
```
The server will start at `http://127.0.0.1:5000/`. Upload a document, let it process, and start asking questions!

## 🧠 How it Works (Under the Hood)
1. **Phase 1 (Parse)**: PyPDF2 extracts raw text from the uploaded document.
2. **Phase 2 (Chunk)**: The text is split into overlapping chunks (e.g., 300 words with 50-word overlap).
3. **Phase 3 (Embed)**: `all-MiniLM-L6-v2` runs locally to turn every chunk into a 384-dimensional vector.
4. **Phase 4 (Store)**: The vectors and text chunks are saved locally to `vector_store.pkl`.
5. **Phase 5 (Retrieve)**: When a question is asked, it is embedded into a vector. A custom `numpy` function calculates the **Cosine Similarity** between the question vector and all document vectors to find the Top 3 matches.
6. **Phase 6 (Generate)**: The Top 3 chunks are injected into a strict system prompt and sent to Gemini to generate the final answer.
