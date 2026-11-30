import os
import PyPDF2
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from sentence_transformers import SentenceTransformer
import requests
import numpy as np
import pickle

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ==========================================
# PHASE 2: Embedding & Custom Vector Store
# ==========================================
print("Loading embedding model (this may take a moment on first run)...")
embedder = SentenceTransformer('all-MiniLM-L6-v2')

# Custom Vector Store to bypass Python 3.14 / ChromaDB compatibility issues!
# We will use scikit-learn to do cosine similarity instead, which shows 
# you understand the math behind RAG.
DB_PATH = "vector_store.pkl"

def load_db():
    if os.path.exists(DB_PATH):
        with open(DB_PATH, 'rb') as f:
            return pickle.load(f)
    return {"documents": [], "embeddings": [], "metadatas": []}

def save_db(db):
    with open(DB_PATH, 'wb') as f:
        pickle.dump(db, f)

# ==========================================
# PHASE 4 Helper: Generation with Grounding
# ==========================================
def generate_answer(question, context_chunks):
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        return "Error: GEMINI_API_KEY environment variable is not set."
    
    context_text = "\n\n---\n\n".join(context_chunks)
    prompt = f"""
You are an expert AI assistant answering questions based on provided documents.
Please answer the question based ONLY on the provided context below.
If the answer is not contained in the context, explicitly say:
"I don't know the answer based on the provided documents."
Do not use outside knowledge.

Context:
{context_text}

Question:
{question}

Answer:
"""
    try:
        # Using a specific model to avoid the high-demand 503 queue on the 'latest' alias
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent?key={api_key}"
        headers = {'Content-Type': 'application/json'}
        data = {
            "contents": [{
                "parts":[{"text": prompt}]
            }]
        }
        
        response = requests.post(url, headers=headers, json=data)
        
        if response.status_code != 200:
            return f"Error from Google API: {response.status_code} - {response.text}"
            
        result = response.json()
        return result['candidates'][0]['content']['parts'][0]['text']
    except Exception as e:
        return f"Error generating answer: {str(e)}"

# ==========================================
# PHASE 1 Helper: Ingestion
# ==========================================
def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    if not words:
        return chunks
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks

# ==========================================
# PHASE 5: Flask API Routes
# ==========================================
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"}), 200

@app.route('/ingest', methods=['POST'])
def ingest():
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
        
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)
        
        text = extract_text_from_pdf(file_path)
        chunks = chunk_text(text)
        
        if not chunks:
            return jsonify({"error": "Could not extract text from PDF"}), 400
            
        embeddings = embedder.encode(chunks).tolist()
        
        # Save to custom vector store
        db = load_db()
        db["documents"].extend(chunks)
        db["embeddings"].extend(embeddings)
        for i in range(len(chunks)):
            db["metadatas"].append({"source": filename, "chunk_index": i})
            
        save_db(db)
        
        return jsonify({
            "message": f"Successfully ingested {filename}", 
            "chunks_stored": len(chunks)
        }), 200

@app.route('/query', methods=['POST'])
def query():
    data = request.json
    question = data.get('question')
    
    if not question:
        return jsonify({"error": "No question provided"}), 400
        
    db = load_db()
    if not db["documents"]:
        return jsonify({"error": "No documents ingested yet. Please upload a PDF first."}), 400
        
    # ==========================================
    # PHASE 3: Custom Retrieval Logic (Math!)
    # ==========================================
    question_embedding = embedder.encode([question])[0]
    
    # Calculate cosine similarity using pure numpy (bypassing scikit-learn issues)
    def cosine_sim(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        
    similarities = [cosine_sim(question_embedding, doc_emb) for doc_emb in db["embeddings"]]
    
    # Get top 3 most similar chunks
    k = 3
    top_indices = np.argsort(similarities)[-k:][::-1]
    
    retrieved_chunks = [db["documents"][i] for i in top_indices]
    sources = [db["metadatas"][i] for i in top_indices]
    
    answer = generate_answer(question, retrieved_chunks)
    
    return jsonify({
        "answer": answer,
        "sources": sources
    }), 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)
