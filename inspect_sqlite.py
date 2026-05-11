import sqlite3
import os

db_path = r"C:\Users\Rooha\Desktop\VR-PROJ-300426\data\qdrant_storage\collection\university_faces\storage.sqlite"
conn = sqlite3.connect(db_path)
cursor = conn.cursor()

# Get the columns of the 'points' table
cursor.execute("PRAGMA table_info(points);")
columns = cursor.fetchall()
print("Columns in 'points' table:")
for col in columns:
    print(f" - {col[1]} ({col[2]})")

# Check if there are any other tables
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
print("\nAll tables:", cursor.fetchall())

conn.close()
