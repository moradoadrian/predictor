import pandas as pd
import numpy as np
from datetime import datetime
from database.connection import get_connection
import config

def compute_elo_change(home_elo, away_elo, home_goals, away_goals, k_factor=30):
    """Calculates new Elo ratings for both teams after a match."""
    # Home advantage added to home team's ELO for expected outcome calculation
    dr = (home_elo + 50.0) - away_elo
    expected_home = 1.0 / (1.0 + 10.0 ** (-dr / 400.0))
    expected_away = 1.0 - expected_home

    if home_goals > away_goals:
        actual_home, actual_away = 1.0, 0.0
    elif home_goals < away_goals:
        actual_home, actual_away = 0.0, 1.0
    else:
        actual_home, actual_away = 0.5, 0.5

    new_home_elo = home_elo + k_factor * (actual_home - expected_home)
    new_away_elo = away_elo + k_factor * (actual_away - expected_away)
    return new_home_elo, new_away_elo

def get_team_history(team_id, matches_df, before_date):
    """Returns matches involving the team that occurred strictly before before_date."""
    # Filter matches where team played and status is FT (Full Time)
    team_matches = matches_df[
        ((matches_df['home_team_id'] == team_id) | (matches_df['away_team_id'] == team_id)) &
        (matches_df['status'] == 'FT') &
        (matches_df['date'] < before_date)
    ]
    return team_matches.sort_values(by='date', ascending=False)

def calculate_rolling_features(team_id, team_history, window=config.HISTORICAL_WINDOW):
    """Calculates rolling statistics (goals, xG, shots, possession, recent form)."""
    if len(team_history) == 0:
        # Defaults if no history exists
        return {
            'form': 1.0,  # average points (0-3)
            'avg_goals_scored': 1.0,
            'avg_goals_conceded': 1.0,
            'avg_xg_scored': 1.0,
            'avg_xg_conceded': 1.0,
            'avg_shots_on_target': 4.0,
            'avg_possession': 50.0,
        }

    recent_matches = team_history.head(window)
    
    goals_scored = []
    goals_conceded = []
    xg_scored = []
    xg_conceded = []
    shots_on_target = []
    possession = []
    points = []

    for _, match in recent_matches.iterrows():
        is_home = match['home_team_id'] == team_id
        
        # Scored / Conceded goals
        gs = match['home_goals'] if is_home else match['away_goals']
        gc = match['away_goals'] if is_home else match['home_goals']
        goals_scored.append(gs)
        goals_conceded.append(gc)

        # xG
        xgs = match['home_xg'] if is_home else match['away_xg']
        xgc = match['away_xg'] if is_home else match['home_xg']
        xg_scored.append(xgs if not pd.isna(xgs) else gs)
        xg_conceded.append(xgc if not pd.isna(xgc) else gc)

        # Shots on target
        sot = match['home_shots_target'] if is_home else match['away_shots_target']
        shots_on_target.append(sot if not pd.isna(sot) else 4.0)

        # Possession
        pos = match['home_possession'] if is_home else match['away_possession']
        possession.append(pos if not pd.isna(pos) else 50.0)

        # Points (for recent form)
        if gs > gc:
            points.append(3)
        elif gs < gc:
            points.append(0)
        else:
            points.append(1)

    # Calculate form: weighted average of points (more recent games have higher weights)
    weights = np.arange(1, len(points) + 1)
    weighted_form = np.average(points[::-1], weights=weights) if len(points) > 0 else 1.0

    return {
        'form': weighted_form,
        'avg_goals_scored': np.mean(goals_scored),
        'avg_goals_conceded': np.mean(goals_conceded),
        'avg_xg_scored': np.mean(xg_scored),
        'avg_xg_conceded': np.mean(xg_conceded),
        'avg_shots_on_target': np.mean(shots_on_target),
        'avg_possession': np.mean(possession),
    }

def calculate_h2h_features(home_id, away_id, matches_df, before_date):
    """Calculates Head-to-Head win ratios for home team, draws, and away team."""
    h2h_matches = matches_df[
        (((matches_df['home_team_id'] == home_id) & (matches_df['away_team_id'] == away_id)) |
         ((matches_df['home_team_id'] == away_id) & (matches_df['away_team_id'] == home_id))) &
        (matches_df['status'] == 'FT') &
        (matches_df['date'] < before_date)
    ]
    
    total = len(h2h_matches)
    if total == 0:
        return 0.33, 0.34, 0.33 # Equal probabilities if no history

    home_wins = 0
    draws = 0
    away_wins = 0

    for _, match in h2h_matches.iterrows():
        is_home_home = match['home_team_id'] == home_id
        hg = match['home_goals']
        ag = match['away_goals']

        if hg == ag:
            draws += 1
        elif hg > ag:
            if is_home_home:
                home_wins += 1
            else:
                away_wins += 1
        else:
            if is_home_home:
                away_wins += 1
            else:
                home_wins += 1

    return home_wins / total, draws / total, away_wins / total

def prepare_features():
    """Main function to load matches, execute ELO algorithm sequentially, and extract features."""
    conn = get_connection()
    
    # Load all teams
    teams_df = pd.read_sql("SELECT * FROM teams", conn)
    team_values = dict(zip(teams_df['id'], teams_df['squad_value']))
    
    # Load all matches
    matches_df = pd.read_sql("SELECT * FROM matches ORDER BY date ASC", conn)
    conn.close()

    if len(matches_df) == 0:
        return pd.DataFrame(), pd.DataFrame()

    # Track ELO ratings sequentially
    # Start all teams at 1500 or their stored values
    current_elos = dict(zip(teams_df['id'], teams_df['elo']))

    # Lists to hold processed match features
    records = []

    # Keep track of last match date for each team to compute rest days
    team_last_date = {}

    for idx, row in matches_df.iterrows():
        match_id = row['id']
        date_str = row['date']
        match_date = datetime.strptime(date_str, "%Y-%m-%d")
        home_id = row['home_team_id']
        away_id = row['away_team_id']
        status = row['status']
        competition = row['competition']

        # 1. Capture ELO ratings BEFORE the match
        home_elo = current_elos.get(home_id, 1500.0)
        away_elo = current_elos.get(away_id, 1500.0)

        # 2. Rest days
        home_last_date = team_last_date.get(home_id)
        away_last_date = team_last_date.get(away_id)
        
        home_rest = min(10, (match_date - home_last_date).days) if home_last_date else 7
        away_rest = min(10, (match_date - away_last_date).days) if away_last_date else 7

        # 3. Rolling stats before this date
        # Use full matches_df for history lookup, filtering by date
        home_history = get_team_history(home_id, matches_df, date_str)
        away_history = get_team_history(away_id, matches_df, date_str)

        home_stats = calculate_rolling_features(home_id, home_history)
        away_stats = calculate_rolling_features(away_id, away_history)

        # 4. H2H statistics
        h2h_home_win, h2h_draw, h2h_away_win = calculate_h2h_features(home_id, away_id, matches_df, date_str)

        # 5. Build Record
        rec = {
            'match_id': match_id,
            'date': date_str,
            'home_team_id': home_id,
            'away_team_id': away_id,
            'home_team_name': teams_df[teams_df['id'] == home_id]['name'].values[0],
            'away_team_name': teams_df[teams_df['id'] == away_id]['name'].values[0],
            'status': status,
            'competition': competition,
            
            # ELOs before match
            'home_elo': home_elo,
            'away_elo': away_elo,
            
            # Values
            'home_squad_value': team_values.get(home_id, 0.0),
            'away_squad_value': team_values.get(away_id, 0.0),
            
            # Rest days
            'home_rest_days': home_rest,
            'away_rest_days': away_rest,
            
            # Home rolling stats
            'home_form': home_stats['form'],
            'home_avg_goals_scored': home_stats['avg_goals_scored'],
            'home_avg_goals_conceded': home_stats['avg_goals_conceded'],
            'home_avg_xg_scored': home_stats['avg_xg_scored'],
            'home_avg_xg_conceded': home_stats['avg_xg_conceded'],
            'home_avg_shots_on_target': home_stats['avg_shots_on_target'],
            'home_avg_possession': home_stats['avg_possession'],

            # Away rolling stats
            'away_form': away_stats['form'],
            'away_avg_goals_scored': away_stats['avg_goals_scored'],
            'away_avg_goals_conceded': away_stats['avg_goals_conceded'],
            'away_avg_xg_scored': away_stats['avg_xg_scored'],
            'away_avg_xg_conceded': away_stats['avg_xg_conceded'],
            'away_avg_shots_on_target': away_stats['avg_shots_on_target'],
            'away_avg_possession': away_stats['avg_possession'],
            
            # H2H
            'h2h_home_wins_ratio': h2h_home_win,
            'h2h_draws_ratio': h2h_draw,
            'h2h_away_wins_ratio': h2h_away_win,
        }

        # Targets (only if played)
        if status == 'FT':
            hg = int(row['home_goals'])
            ag = int(row['away_goals'])
            rec['home_goals'] = hg
            rec['away_goals'] = ag
            
            # Outcome mapping: 0 = Away Win, 1 = Draw, 2 = Home Win
            if hg > ag:
                rec['outcome'] = 2
            elif hg < ag:
                rec['outcome'] = 0
            else:
                rec['outcome'] = 1

            rec['over_2_5'] = 1 if (hg + ag) > 2.5 else 0
            rec['btts'] = 1 if (hg > 0 and ag > 0) else 0

            # 6. Update Elo ratings sequentially AFTER the match is played
            new_home_elo, new_away_elo = compute_elo_change(home_elo, away_elo, hg, ag)
            current_elos[home_id] = new_home_elo
            current_elos[away_id] = new_away_elo

        # Update last match dates
        team_last_date[home_id] = match_date
        team_last_date[away_id] = match_date

        records.append(rec)

    # Convert to DataFrame
    df = pd.DataFrame(records)

    # Split into historical (played) and upcoming (not started)
    historical_df = df[df['status'] == 'FT'].copy()
    upcoming_df = df[df['status'] == 'NS'].copy()

    # Drop target columns from upcoming
    target_cols = ['home_goals', 'away_goals', 'outcome', 'over_2_5', 'btts']
    for col in target_cols:
        if col in upcoming_df.columns:
            upcoming_df = upcoming_df.drop(columns=[col])

    return historical_df, upcoming_df
