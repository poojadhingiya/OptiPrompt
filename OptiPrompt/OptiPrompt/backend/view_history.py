import sqlite3
import os

def view_history():
    db_path = "history.db"
    if not os.path.exists(db_path):
        print("❌ No history database found yet. Run an optimization first!")
        return

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id, timestamp, original_prompt, bleu_score FROM history ORDER BY id DESC LIMIT 5")
        rows = cursor.fetchall()
        
        print("\n" + "="*50)
        print("📜 SQL HISTORY VIEWER (Recent 5 Optimizations)")
        print("="*50)
        
        if not rows:
            print("Database is empty. Try optimizing a prompt in the UI!")
        else:
            for row in rows:
                print(f"ID: {row[0]} | Time: {row[1]}")
                print(f"Prompt: {row[2][:50]}...")
                print(f"BLEU Score: {row[3]:.3f}")
                print("-" * 50)
        
        conn.close()
    except Exception as e:
        print(f"❌ Error reading SQL: {e}")

if __name__ == "__main__":
    view_history()
