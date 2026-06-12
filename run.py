import os
import sys
from database.connection import init_db
from data.ingestion import run_ingestion
from training.train import train_pipeline

def main():
    print("==================================================")
    # 1. Initialize DB
    print("[1/3] Initializing SQLite database...")
    init_db()
    
    # 2. Seed Data (Scraping live EPL data or generating mock fallback)
    print("[2/3] Seeding database with matches...")
    run_ingestion()
    
    # 3. Train Models
    print("[3/3] Running feature pipeline & training models...")
    train_pipeline()
    print("==================================================")
    print("All setups and training steps completed successfully.")
    print("To run the interactive Streamlit dashboard, execute:")
    print("  streamlit run dashboard/app.py")
    print("==================================================")

if __name__ == "__main__":
    main()
