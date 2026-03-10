import sqlite3
import pandas as pd
import os
import time

def import_data(csv_path, db_path):
    print(f"Loading data from {csv_path}...")
    start_time = time.time()
    
    try:
        # Load the CSV utilizing chunking if it's too large, but pandas can usually handle 300k rows
        df = pd.read_csv(csv_path)
        print(f"Successfully loaded {len(df)} rows. Processing...")
        
        # We don't need the 'Unnamed: 0' index column if it exists
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
            
        # Connect to SQLite (this creates the file if it doesn't exist)
        conn = sqlite3.connect(db_path)
        
        # Write the data to a SQLite table named 'flights'
        print("Writing to SQLite database (this may take a minute)...")
        df.to_sql('flights', conn, if_exists='replace', index=False)
        
        # Create some indexes to speed up future queries
        print("Creating database indexes for fast searching...")
        cursor = conn.cursor()
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_source_dest ON flights(source_city, destination_city)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_airline ON flights(airline)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_class ON flights(class)')
        conn.commit()
        
        conn.close()
        
        end_time = time.time()
        print(f"Database created successfully at {db_path}")
        print(f"Total time elapsed: {end_time - start_time:.2f} seconds")
        
    except Exception as e:
        print(f"Error during import: {e}")

if __name__ == "__main__":
    CSV_FILE = r"C:\Users\gagan\Downloads\Clean_Dataset.csv\Clean_Dataset.csv"
    DB_FILE = r"C:\Users\gagan\.gemini\antigravity\scratch\flight-ai-app\flights.db"
    
    import_data(CSV_FILE, DB_FILE)
