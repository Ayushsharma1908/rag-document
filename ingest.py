import os
import PyPDF2

def extract_text_from_pdf(pdf_path):
    """
    Extracts text from a given PDF file.
    """
    text = ""
    try:
        with open(pdf_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            for page_num in range(len(reader.pages)):
                page = reader.pages[page_num]
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
    return text

def chunk_text(text, chunk_size=300, overlap=50):
    """
    Splits text into chunks of approximately `chunk_size` words, 
    with an overlap of `overlap` words.
    
    Why this matters:
    - Chunk Size (300-500 tokens/words): Small enough to capture specific semantic meaning 
      without bringing in too much irrelevant noise. Large enough to have full context.
    - Overlap (50 tokens/words): Prevents cutting a sentence or concept in half at the 
      chunk boundary. It ensures continuity between chunks.
    """
    words = text.split()
    chunks = []
    
    if not words:
        return chunks
        
    i = 0
    while i < len(words):
        chunk_words = words[i:i + chunk_size]
        chunk = " ".join(chunk_words)
        chunks.append(chunk)
        
        # Move our index forward by (chunk_size - overlap)
        # to ensure the next chunk overlaps with the current one.
        i += chunk_size - overlap
        
    return chunks

if __name__ == "__main__":
    print("Ingestion pipeline ready. We can test this once we have a PDF!")
