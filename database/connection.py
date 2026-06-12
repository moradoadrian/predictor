import sqlite3
import json
from config import DATABASE_PATH

def get_connection():
    """Returns a connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema if it doesn't exist."""
    conn = get_connection()
    cursor = conn.cursor()

    # Enable foreign keys
    cursor.execute("PRAGMA foreign_keys = ON;")

    # Create Teams Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS teams (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            elo REAL DEFAULT 1500.0,
            squad_value REAL DEFAULT 0.0
        );
    """)

    # Create Matches Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS matches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            home_team_id INTEGER NOT NULL,
            away_team_id INTEGER NOT NULL,
            home_goals INTEGER,
            away_goals INTEGER,
            home_xg REAL,
            away_xg REAL,
            home_possession REAL,
            away_possession REAL,
            home_shots_target REAL,
            away_shots_target REAL,
            home_injuries INTEGER DEFAULT 0,
            away_injuries INTEGER DEFAULT 0,
            competition TEXT,
            status TEXT DEFAULT 'FT',
            FOREIGN KEY (home_team_id) REFERENCES teams (id),
            FOREIGN KEY (away_team_id) REFERENCES teams (id)
        );
    """)

    # Create Predictions Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            match_id INTEGER UNIQUE NOT NULL,
            home_win_prob REAL NOT NULL,
            draw_prob REAL NOT NULL,
            away_win_prob REAL NOT NULL,
            predicted_home_goals REAL NOT NULL,
            predicted_away_goals REAL NOT NULL,
            over_2_5_prob REAL NOT NULL,
            under_2_5_prob REAL NOT NULL,
            btts_prob REAL NOT NULL,
            most_probable_score TEXT NOT NULL,
            confidence_score REAL NOT NULL,
            factors TEXT,
            diagnostics TEXT,
            FOREIGN KEY (match_id) REFERENCES matches (id)
        );
    """)

    # Create Model Metrics Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_name TEXT NOT NULL,
            target TEXT NOT NULL,
            accuracy REAL,
            precision REAL,
            recall REAL,
            f1 REAL,
            mae_goals REAL,
            rmse_goals REAL,
            log_loss REAL,
            brier_score REAL,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
    """)

    conn.commit()
    conn.close()

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully.")
