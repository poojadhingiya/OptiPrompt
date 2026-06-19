import chromadb
import sqlite3
import os

client = None
collection = None

# A tiny seed dataset to start with
SEED_DATA = [
    {
        "bad": "write python code for calculator",
        "good": "Act as an expert Python developer. Write a robust, object-oriented calculator class in Python with methods for addition, subtraction, multiplication, and division. Include error handling for division by zero and type checking for inputs."
    },
    {
        "bad": "explain machine learning",
        "good": "Act as an expert AI educator. Please provide a clear, comprehensive, and accurate explanation of machine learning. Structure your response with a brief overview, core concepts (like training data, algorithms, and models), and practical real-world applications. Ensure the tone is highly informative and easy to understand."
    },
    {
        "bad": "fix this bug in my react app",
        "good": "I am encountering a 'TypeError: Cannot read properties of undefined (reading 'map')' in my React component. Here is my code: [insert code]. Can you identify the root cause, explain why it happens, and provide the corrected code snippet?"
    }
]

def init_db():
    global client, collection
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name="prompts_v2")
    
    # Check if empty, then seed
    if collection.count() == 0:
        print("Seeding Vector DB with initial data...")
        docs = [item["bad"] for item in SEED_DATA]
        metadatas = [{"optimized": item["good"]} for item in SEED_DATA]
        ids = [f"id_{i}" for i in range(len(SEED_DATA))]
        
        collection.add(
            documents=docs,
            metadatas=metadatas,
            ids=ids
        )
    
    # Initialize SQL Database for History
    conn = sqlite3.connect("history.db")
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            original_prompt TEXT,
            optimized_prompt TEXT,
            bleu_score REAL
        )
    ''')
    conn.commit()
    conn.close()

def add_prompt_pair(bad_prompt: str, good_prompt: str):
    idx = collection.count()
    collection.add(
        documents=[bad_prompt],
        metadatas=[{"optimized": good_prompt}],
        ids=[f"id_{idx}"]
    )

def save_to_history(original, optimized, bleu):
    """Saves to SQL History DB"""
    try:
        conn = sqlite3.connect("history.db")
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO history (original_prompt, optimized_prompt, bleu_score) VALUES (?, ?, ?)",
            (original, optimized, bleu)
        )
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error saving to SQL: {e}")

def get_similar_prompts(query: str, n_results: int = 1):
    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )
    
    similar_pairs = []
    if results['documents'] and len(results['documents'][0]) > 0:
        docs = results['documents'][0]
        metas = results['metadatas'][0]
        distances = results['distances'][0]
        for i in range(len(docs)):
            # Only return as a match if the semantic distance is close enough
            # (threshold 1.2 works well for MiniLM embeddings)
            if distances[i] < 1.2:
                similar_pairs.append({
                    "bad": docs[i],
                    "good": metas[i]["optimized"]
                })
    return similar_pairs
