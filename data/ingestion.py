import sqlite3
import random
import json
from datetime import datetime, timedelta
import numpy as np
from database.connection import get_connection

class DataIngester:
    """Base interface for football data ingestion."""
    def fetch_and_save_data(self):
        raise NotImplementedError("This method must be implemented by subclasses.")

class MockDataIngester(DataIngester):
    """Generates highly realistic World Cup national team data for development, backtesting, and demo purposes."""
    
    TEAMS = [
        {"name": "Argentina", "elo": 2050.0, "squad_value": 800.0},
        {"name": "France", "elo": 2030.0, "squad_value": 1050.0},
        {"name": "Brazil", "elo": 2010.0, "squad_value": 1000.0},
        {"name": "England", "elo": 2000.0, "squad_value": 1100.0},
        {"name": "Spain", "elo": 1980.0, "squad_value": 900.0},
        {"name": "Portugal", "elo": 1970.0, "squad_value": 850.0},
        {"name": "Germany", "elo": 1950.0, "squad_value": 800.0},
        {"name": "Netherlands", "elo": 1940.0, "squad_value": 750.0},
        {"name": "Italy", "elo": 1920.0, "squad_value": 700.0},
        {"name": "Uruguay", "elo": 1910.0, "squad_value": 450.0},
        {"name": "Colombia", "elo": 1900.0, "squad_value": 300.0},
        {"name": "Croatia", "elo": 1880.0, "squad_value": 350.0},
        {"name": "Belgium", "elo": 1870.0, "squad_value": 600.0},
        {"name": "USA", "elo": 1840.0, "squad_value": 350.0},
        {"name": "Mexico", "elo": 1810.0, "squad_value": 220.0},
        {"name": "Morocco", "elo": 1850.0, "squad_value": 350.0},
        {"name": "Senegal", "elo": 1820.0, "squad_value": 300.0},
        {"name": "Switzerland", "elo": 1830.0, "squad_value": 280.0},
        {"name": "Japan", "elo": 1820.0, "squad_value": 250.0},
        {"name": "Korea Republic", "elo": 1790.0, "squad_value": 180.0},
        {"name": "Sweden", "elo": 1780.0, "squad_value": 200.0},
        {"name": "Türkiye", "elo": 1770.0, "squad_value": 220.0},
        {"name": "Denmark", "elo": 1810.0, "squad_value": 300.0},
        {"name": "Ukraine", "elo": 1780.0, "squad_value": 250.0},
        {"name": "Paraguay", "elo": 1740.0, "squad_value": 150.0},
        {"name": "Ecuador", "elo": 1790.0, "squad_value": 200.0},
        {"name": "Czechia", "elo": 1750.0, "squad_value": 160.0},
        {"name": "Scotland", "elo": 1740.0, "squad_value": 180.0},
        {"name": "Chile", "elo": 1720.0, "squad_value": 100.0},
        {"name": "Egypt", "elo": 1730.0, "squad_value": 120.0},
        {"name": "Nigeria", "elo": 1740.0, "squad_value": 250.0},
        {"name": "Cameroon", "elo": 1710.0, "squad_value": 140.0},
        {"name": "Ghana", "elo": 1700.0, "squad_value": 150.0},
        {"name": "Bosnia and Herzegovina", "elo": 1680.0, "squad_value": 100.0},
        {"name": "Canada", "elo": 1750.0, "squad_value": 180.0},
        {"name": "South Africa", "elo": 1670.0, "squad_value": 50.0},
        {"name": "Qatar", "elo": 1650.0, "squad_value": 30.0},
        {"name": "Haiti", "elo": 1610.0, "squad_value": 15.0},
        {"name": "Australia", "elo": 1730.0, "squad_value": 80.0},
        {"name": "Tunisia", "elo": 1690.0, "squad_value": 60.0},
        {"name": "Saudi Arabia", "elo": 1660.0, "squad_value": 40.0},
        {"name": "Iran", "elo": 1730.0, "squad_value": 60.0},
        {"name": "Curaçao", "elo": 1550.0, "squad_value": 15.0},
        {"name": "Côte d'Ivoire", "elo": 1780.0, "squad_value": 250.0},
        {"name": "Cabo Verde", "elo": 1680.0, "squad_value": 40.0},
        {"name": "Costa Rica", "elo": 1650.0, "squad_value": 30.0},
        {"name": "Panama", "elo": 1670.0, "squad_value": 25.0},
        {"name": "Peru", "elo": 1710.0, "squad_value": 60.0}
    ]

    def fetch_and_save_data(self):
        """Generates historical international matches and seeds World Cup 2026 fixtures."""
        conn = get_connection()
        cursor = conn.cursor()

        # Disable foreign keys temporarily to clean tables safely
        cursor.execute("PRAGMA foreign_keys = OFF;")
        cursor.execute("DELETE FROM predictions")
        cursor.execute("DELETE FROM matches")
        cursor.execute("DELETE FROM teams")
        cursor.execute("PRAGMA foreign_keys = ON;")
        conn.commit()

        # 1. Insert Teams
        team_id_map = {}
        for team in self.TEAMS:
            cursor.execute(
                "INSERT INTO teams (name, elo, squad_value) VALUES (?, ?, ?)",
                (team["name"], team["elo"], team["squad_value"])
            )
            team_id_map[team["name"]] = cursor.lastrowid

        conn.commit()
        print(f"Seeded {len(self.TEAMS)} national teams.")

        # 2. Generate Historical Matches (Friendly & Qualifiers)
        # We generate 800 historical matches over the last 500 days
        print("Generating mock national team match history...")
        current_time = datetime.now()
        
        # We'll create random pairings of teams
        num_historical_matches = 800
        team_names = list(team_id_map.keys())
        
        for _ in range(num_historical_matches):
            home = random.choice(team_names)
            # Find an away team that is different
            away = random.choice([t for t in team_names if t != home])
            
            home_id = team_id_map[home]
            away_id = team_id_map[away]
            
            # Select random date in the past (up to 2 days ago, June 10, 2026)
            days_ago = random.randint(2, 500)
            match_date = current_time - timedelta(days=days_ago)
            
            home_elo = next(t["elo"] for t in self.TEAMS if t["name"] == home)
            away_elo = next(t["elo"] for t in self.TEAMS if t["name"] == away)
            
            # ELO based goals lambda
            elo_diff = (home_elo - away_elo + 50.0) / 400.0
            lambda_home = np.exp(elo_diff) * 1.35
            lambda_away = np.exp(-elo_diff) * 1.10
            
            home_goals = int(np.random.poisson(lambda_home))
            away_goals = int(np.random.poisson(lambda_away))
            
            home_xg = max(0.1, home_goals + np.random.uniform(-0.6, 0.6))
            away_xg = max(0.1, away_goals + np.random.uniform(-0.6, 0.6))
            
            elo_sum = home_elo + away_elo
            base_possession = (home_elo + 50.0) / (elo_sum + 50.0) * 100.0
            home_possession = np.clip(np.random.normal(base_possession, 5.0), 30.0, 70.0)
            away_possession = 100.0 - home_possession
            
            home_shots_target = max(0.0, int(home_xg * 3.0 + np.random.normal(0, 1.5)))
            away_shots_target = max(0.0, int(away_xg * 3.0 + np.random.normal(0, 1.5)))
            
            home_injuries = int(np.random.poisson(1.2))
            away_injuries = int(np.random.poisson(1.2))
            
            cursor.execute("""
                INSERT INTO matches (
                    date, home_team_id, away_team_id, home_goals, away_goals, 
                    home_xg, away_xg, home_possession, away_possession, 
                    home_shots_target, away_shots_target, home_injuries, away_injuries, 
                    competition, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                match_date.strftime("%Y-%m-%d"), home_id, away_id, home_goals, away_goals,
                home_xg, away_xg, home_possession, away_possession,
                home_shots_target, away_shots_target, home_injuries, away_injuries,
                "World Cup Qualifiers", "FT"
            ))

        # 3. Seed World Cup 2026 Matches
        print("Seeding World Cup 2026 matches...")
        
        # Played Match on June 11, 2026
        # Mexico vs South Africa: 2 - 0
        mexico_id = team_id_map['Mexico']
        sa_id = team_id_map['South Africa']
        cursor.execute("""
            INSERT INTO matches (
                date, home_team_id, away_team_id, home_goals, away_goals, 
                home_xg, away_xg, home_possession, away_possession, 
                home_shots_target, away_shots_target, home_injuries, away_injuries, 
                competition, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            "2026-06-11", mexico_id, sa_id, 2, 0,
            1.8, 0.4, 58.0, 42.0,
            6, 1, 1, 2,
            "World Cup 2026", "FT"
        ))

        # Upcoming matches on June 12, 2026 (Today)
        # Canada vs Bosnia and Herzegovina
        # USA vs Paraguay
        # Korea Republic vs Czechia
        today_matches = [
            ("Canada", "Bosnia and Herzegovina", "2026-06-12"),
            ("USA", "Paraguay", "2026-06-12"),
            ("Korea Republic", "Czechia", "2026-06-12")
        ]
        
        # Future matches
        upcoming_matches = [
            ("Qatar", "Switzerland", "2026-06-13"),
            ("Brazil", "Morocco", "2026-06-13"),
            ("Haiti", "Scotland", "2026-06-13"),
            ("Australia", "Türkiye", "2026-06-13"),
            ("Germany", "Curaçao", "2026-06-14"),
            ("Netherlands", "Japan", "2026-06-14"),
            ("Côte d'Ivoire", "Ecuador", "2026-06-14"),
            ("Sweden", "Tunisia", "2026-06-14"),
            ("Spain", "Cabo Verde", "2026-06-15"),
            ("Belgium", "Egypt", "2026-06-15")
        ]
        
        all_wc_upcoming = today_matches + upcoming_matches
        
        for home, away, date_str in all_wc_upcoming:
            home_id = team_id_map[home]
            away_id = team_id_map[away]
            cursor.execute("""
                INSERT INTO matches (
                    date, home_team_id, away_team_id, competition, status
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                date_str, home_id, away_id,
                "World Cup 2026", "NS"
            ))

        conn.commit()
        conn.close()
        print("Mock World Cup database generation completed successfully.")

class UnderstatScraper(DataIngester):
    """Placeholder or fallback scraper (disabled for WC context)."""
    def fetch_and_save_data(self):
        raise NotImplementedError("Understat scraper not available in World Cup mode.")

class FootballDataIngester(DataIngester):
    """Placeholder or fallback API ingester (disabled for WC context)."""
    def fetch_and_save_data(self):
        raise NotImplementedError("FootballData ingester not available in World Cup mode.")

def run_ingestion():
    """Main ingestion entry point. Directly runs MockDataIngester configured for World Cup 2026."""
    print("Beginning World Cup 2026 data ingestion...")
    mock_ingester = MockDataIngester()
    mock_ingester.fetch_and_save_data()
