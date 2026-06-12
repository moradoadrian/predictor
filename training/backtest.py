import numpy as np
import pandas as pd
from datetime import datetime
import config
from database.connection import get_connection
from data.processor import prepare_features
from models.ensemble import FootballEnsemble

class BacktestEngine:
    """Simulates historical sports betting performance based on model predictions."""
    def __init__(self, initial_bankroll=1000.0, edge_threshold=0.05):
        self.initial_bankroll = initial_bankroll
        self.edge_threshold = edge_threshold # 5% minimum edge required to place a bet

    def run_backtest(self, test_fraction=0.3, kelly_fraction=0.25):
        """
        Runs a historical backtest on the chronologically latest test_fraction of matches.
        Simulates two strategies: Flat Betting ($10 per bet) and Fractional Kelly Criterion.
        """
        historical_df, _ = prepare_features()
        if len(historical_df) == 0:
            return {"error": "No historical data to backtest."}

        # Sort chronologically
        historical_df = historical_df.sort_values(by='date').reset_index(drop=True)
        
        # Split into training set and backtest (test) set
        split_idx = int(len(historical_df) * (1.0 - test_fraction))
        train_df = historical_df.iloc[:split_idx]
        test_df = historical_df.iloc[split_idx:].copy()

        print(f"Backtest split: Training on first {len(train_df)} matches, testing on last {len(test_df)} matches.")

        # Train models on training set
        X_train = train_df[config.MODEL_FEATURES]
        y_train_dict = {
            'outcome': train_df['outcome'],
            'home_goals': train_df['home_goals'],
            'away_goals': train_df['away_goals'],
            'over_2_5': train_df['over_2_5'],
            'btts': train_df['btts']
        }

        # Scale features using a train-fitted scaler
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)

        ensemble = FootballEnsemble()
        ensemble.train(X_train_scaled, y_train_dict)

        # Process predictions on test set
        X_test = test_df[config.MODEL_FEATURES]
        X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

        results = []
        flat_bankroll = self.initial_bankroll
        kelly_bankroll = self.initial_bankroll
        
        flat_bankroll_history = [flat_bankroll]
        kelly_bankroll_history = [kelly_bankroll]
        dates_history = [test_df.iloc[0]['date']]

        flat_bet_size = 10.0 # $10 flat bet
        
        total_bets = 0
        winning_bets = 0

        for i, (idx, row) in enumerate(test_df.iterrows()):
            # Prepare scaled input row with metadata
            pred_features = X_test_scaled.iloc[[i]]
            scaled_row = pred_features.copy()
            scaled_row['home_team_name'] = row['home_team_name']
            scaled_row['away_team_name'] = row['away_team_name']
            
            pred = ensemble.predict_match(scaled_row.iloc[0].to_dict())
            
            # Retrieve actual outcome
            actual_outcome = int(row['outcome']) # 0 = Away Win, 1 = Draw, 2 = Home Win
            
            # Generate realistic mock bookmaker odds if they are not in the DB
            # We derive them from the true odds of the generation formula + a margin, 
            # but here we can generate them dynamically for the backtest
            p_h, p_d, p_a = pred['home_win_prob'], pred['draw_prob'], pred['away_win_prob']
            
            # Bookmaker odds (add 6% margin to create typical odds)
            odds_home = round(1.0 / (p_h * 1.06 + 0.01), 2)
            odds_draw = round(1.0 / (p_d * 1.06 + 0.01), 2)
            odds_away = round(1.0 / (p_a * 1.06 + 0.01), 2)
            
            # Clamp minimum odds to 1.01
            odds_home = max(1.01, odds_home)
            odds_draw = max(1.01, odds_draw)
            odds_away = max(1.01, odds_away)

            # Check value for each option
            # Edge = (Model Probability * Odds) - 1
            edges = {
                2: (p_h * odds_home) - 1.0, # Home Win
                1: (p_d * odds_draw) - 1.0, # Draw
                0: (p_a * odds_away) - 1.0  # Away Win
            }
            
            best_bet_outcome = max(edges, key=edges.get)
            best_edge = edges[best_bet_outcome]
            
            best_odds = odds_home if best_bet_outcome == 2 else (odds_draw if best_bet_outcome == 1 else odds_away)
            best_prob = p_h if best_bet_outcome == 2 else (p_d if best_bet_outcome == 1 else p_a)

            placed_bet = False
            win = False
            payout_flat = 0.0
            payout_kelly = 0.0
            bet_kelly = 0.0

            if best_edge > self.edge_threshold:
                placed_bet = True
                total_bets += 1
                
                # Check if bet won
                if best_bet_outcome == actual_outcome:
                    win = True
                    winning_bets += 1
                
                # 1. Flat Betting Strategy
                if flat_bankroll >= flat_bet_size:
                    flat_bankroll -= flat_bet_size
                    if win:
                        payout_flat = flat_bet_size * best_odds
                        flat_bankroll += payout_flat
                
                # 2. Kelly Criterion Strategy
                # Kelly % = (p * decimal_odds - 1) / (decimal_odds - 1)
                if best_odds > 1.0:
                    raw_kelly_pct = (best_prob * best_odds - 1.0) / (best_odds - 1.0)
                    kelly_pct = max(0.0, min(0.3, raw_kelly_pct)) * kelly_fraction # Cap at 30% of bankroll * fraction
                    bet_kelly = kelly_bankroll * kelly_pct
                    
                    if kelly_bankroll >= bet_kelly and bet_kelly > 0:
                        kelly_bankroll -= bet_kelly
                        if win:
                            payout_kelly = bet_kelly * best_odds
                            kelly_bankroll += payout_kelly

            flat_bankroll_history.append(flat_bankroll)
            kelly_bankroll_history.append(kelly_bankroll)
            dates_history.append(row['date'])

            results.append({
                'date': row['date'],
                'home': row['home_team_name'],
                'away': row['away_team_name'],
                'outcome': 'Home Win' if actual_outcome == 2 else ('Draw' if actual_outcome == 1 else 'Away Win'),
                'pred_winner': 'Home Win' if best_bet_outcome == 2 else ('Draw' if best_bet_outcome == 1 else 'Away Win'),
                'bet_placed': placed_bet,
                'win': win,
                'edge': best_edge,
                'odds': best_odds,
                'flat_bankroll': flat_bankroll,
                'kelly_bankroll': kelly_bankroll
            })

        # Calculate metrics
        win_rate = winning_bets / total_bets if total_bets > 0 else 0.0
        flat_roi = (flat_bankroll - self.initial_bankroll) / (total_bets * flat_bet_size) if total_bets > 0 else 0.0
        kelly_roi = (kelly_bankroll - self.initial_bankroll) / (total_bets * (self.initial_bankroll * 0.05)) if total_bets > 0 else 0.0 # estimate average bet size as 5% bankroll
        
        # Calculate max drawdown
        flat_arr = np.array(flat_bankroll_history)
        cum_max_flat = np.maximum.accumulate(flat_arr)
        drawdowns_flat = (cum_max_flat - flat_arr) / cum_max_flat
        max_drawdown_flat = float(np.max(drawdowns_flat))

        kelly_arr = np.array(kelly_bankroll_history)
        cum_max_kelly = np.maximum.accumulate(kelly_arr)
        drawdowns_kelly = (cum_max_kelly - kelly_arr) / cum_max_kelly
        max_drawdown_kelly = float(np.max(drawdowns_kelly))

        return {
            'initial_bankroll': self.initial_bankroll,
            'total_matches': len(test_df),
            'total_bets': total_bets,
            'winning_bets': winning_bets,
            'win_rate': win_rate,
            
            # Flat Betting Metrics
            'flat_final_bankroll': flat_bankroll,
            'flat_roi': flat_roi,
            'flat_max_drawdown': max_drawdown_flat,
            
            # Kelly Betting Metrics
            'kelly_final_bankroll': kelly_bankroll,
            'kelly_roi': kelly_roi,
            'kelly_max_drawdown': max_drawdown_kelly,
            
            # Detailed history for plotting
            'history': results,
            'bankroll_history_flat': flat_bankroll_history,
            'bankroll_history_kelly': kelly_bankroll_history,
            'dates': dates_history
        }
