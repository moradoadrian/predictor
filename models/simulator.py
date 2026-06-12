import numpy as np
from collections import Counter
import config

class MonteCarloSimulator:
    """Runs Monte Carlo simulations for football matches using Poisson distributions."""
    def __init__(self, n_simulations=config.MONTE_CARLO_SIMULATIONS):
        self.n_simulations = n_simulations

    def simulate_match(self, home_expected_goals, away_expected_goals):
        """
        Simulates a match 100,000 times using Poisson distributions.
        Returns probabilities and score statistics.
        """
        # Constrain lambda to realistic ranges (0.1 to 5.0 goals per match) to avoid statistical explosions
        lambda_home = max(0.1, min(home_expected_goals, 5.0))
        lambda_away = max(0.1, min(away_expected_goals, 5.0))

        # Draw goal samples from Poisson distributions
        home_goals_sim = np.random.poisson(lambda_home, self.n_simulations)
        away_goals_sim = np.random.poisson(lambda_away, self.n_simulations)

        # Calculate Win/Draw/Away outcomes
        home_wins = np.sum(home_goals_sim > away_goals_sim)
        draws = np.sum(home_goals_sim == away_goals_sim)
        away_wins = np.sum(home_goals_sim < away_goals_sim)

        # Probabilities
        home_win_prob = float(home_wins / self.n_simulations)
        draw_prob = float(draws / self.n_simulations)
        away_win_prob = float(away_wins / self.n_simulations)

        # Over/Under 2.5 Goals
        total_goals = home_goals_sim + away_goals_sim
        over_2_5_prob = float(np.sum(total_goals > 2.5) / self.n_simulations)
        under_2_5_prob = 1.0 - over_2_5_prob

        # Both Teams to Score (BTTS)
        btts_prob = float(np.sum((home_goals_sim > 0) & (away_goals_sim > 0)) / self.n_simulations)

        # Find the most probable score line (mode of joint distributions)
        scores = [f"{h}-{a}" for h, a in zip(home_goals_sim, away_goals_sim)]
        score_counts = Counter(scores)
        most_common_score, count = score_counts.most_common(1)[0]
        most_common_score_prob = float(count / self.n_simulations)

        # Format most common score as "H - A"
        formatted_score = most_common_score.replace("-", " - ")

        return {
            'home_win_prob': home_win_prob,
            'draw_prob': draw_prob,
            'away_win_prob': away_win_prob,
            'over_2_5_prob': over_2_5_prob,
            'under_2_5_prob': under_2_5_prob,
            'btts_prob': btts_prob,
            'most_probable_score': formatted_score,
            'score_probability': most_common_score_prob
        }
