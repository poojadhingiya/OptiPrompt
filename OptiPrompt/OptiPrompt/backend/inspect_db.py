import chromadb
import os

def inspect():
    db_path = "./chroma_db"
    if not os.path.exists(db_path):
        print(f"❌ Database folder not found at {db_path}")
        return

    try:
        client = chromadb.PersistentClient(path=db_path)
        # In your code the collection is named 'prompts_v2'
        collection = client.get_collection(name="prompts_v2")
        
        count = collection.count()
        print("\n" + "="*30)
        print("📁 DATABASE INSPECTOR")
        print("="*30)
        print(f"✅ Connection: SUCCESS")
        print(f"📊 Total items stored: {count}")
        
        if count > 0:
            print("\n🔍 Peeking at data (First entry):")
            data = collection.peek(limit=1)
            print(f"   Original: {data['documents'][0]}")
            print(f"   Optimized: {data['metadatas'][0]['optimized']}")
        print("="*30 + "\n")
        
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    inspect()
