import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "football_predictions.db"
MODELS_DIR = BASE_DIR / "saved_models"

# Ensure models directory exists
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Data Source Configurations
API_FOOTBALL_KEY = os.getenv("API_FOOTBALL_KEY", "YOUR_FREE_OR_PAID_KEY")
FOOTBALL_DATA_KEY = os.getenv("FOOTBALL_DATA_KEY", "YOUR_FOOTBALL_DATA_KEY")

# Processing Settings
MIN_MATCHES_FOR_PREDICTION = 5  # Minimum historical matches needed for form calculation
HISTORICAL_WINDOW = 20          # Number of previous matches to analyze for recent form

# Simulation Parameters
MONTE_CARLO_SIMULATIONS = 100000

# Model Settings
MODEL_FEATURES = [
    'home_elo', 'away_elo',
    'home_form', 'away_form',
    'home_avg_goals_scored', 'home_avg_goals_conceded',
    'away_avg_goals_scored', 'away_avg_goals_conceded',
    'home_avg_xg_scored', 'home_avg_xg_conceded',
    'away_avg_xg_scored', 'away_avg_xg_conceded',
    'home_avg_shots_on_target', 'away_avg_shots_on_target',
    'home_avg_possession', 'away_avg_possession',
    'home_rest_days', 'away_rest_days',
    'home_squad_value', 'away_squad_value',
    'h2h_home_wins_ratio', 'h2h_draws_ratio', 'h2h_away_wins_ratio'
]

TARGET_COLUMNS = {
    'outcome': 'outcome',       # 1 = Home Win, 0 = Draw, -1 = Away Win (multiclass: 0, 1, 2)
    'home_goals': 'home_goals', # regression/poisson
    'away_goals': 'away_goals'  # regression/poisson
}
