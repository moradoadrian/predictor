import numpy as np
import pandas as pd
from pathlib import Path
from models.random_forest import RandomForestModel
from models.xgboost_model import XGBoostModel
from models.lightgbm_model import LightGBMModel
from models.deep_learning import DeepLearningModel
from models.simulator import MonteCarloSimulator
import config

class FootballEnsemble:
    """Ensemble model that trains and combines multiple models for football prediction."""
    def __init__(self, models_dir=config.MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.simulator = MonteCarloSimulator()
        
        # Define the models we will ensemble
        self.model_classes = {
            'rf': RandomForestModel,
            'xgb': XGBoostModel,
            'lgb': LightGBMModel,
            'nn': DeepLearningModel
        }
        
        self.targets = ['outcome', 'home_goals', 'away_goals', 'over_2_5', 'btts']
        self.models = {}

    def _get_model_path(self, model_name, target):
        return self.models_dir / f"{model_name}_{target}.joblib"

    def train(self, X, y_dict):
        """
        Trains all sub-models for all targets.
        y_dict should contain keys matching self.targets.
        """
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        for target in self.targets:
            if target not in y_dict:
                continue
            
            y = y_dict[target]
            target_type = 'classification' if target in ['outcome', 'over_2_5', 'btts'] else 'regression'
            
            self.models[target] = {}
            for name, model_cls in self.model_classes.items():
                print(f"Training {name.upper()} model for target: {target}...")
                model_inst = model_cls(target_type=target_type)
                model_inst.train(X, y)
                
                # Save model
                model_path = self._get_model_path(name, target)
                model_inst.save(model_path)
                self.models[target][name] = model_inst

    def load_models(self):
        """Loads all pre-trained models from disk."""
        for target in self.targets:
            target_type = 'classification' if target in ['outcome', 'over_2_5', 'btts'] else 'regression'
            self.models[target] = {}
            for name, model_cls in self.model_classes.items():
                model_path = self._get_model_path(name, target)
                if model_path.exists():
                    model_inst = model_cls(target_type=target_type)
                    model_inst.load(model_path)
                    self.models[target][name] = model_inst
                else:
                    raise FileNotFoundError(f"Model file {model_path} not found. Please train models first.")
        
        # Load scaler
        scaler_path = self.models_dir / "scaler.joblib"
        if scaler_path.exists():
            import joblib
            self.scaler = joblib.load(scaler_path)
        else:
            self.scaler = None

    def predict_match(self, match_features_row):
        """
        Predicts a single match's outcome using the ensemble.
        match_features_row is a dict or a pandas Series/DataFrame row.
        """
        # Convert row to DataFrame if it is a dict or Series
        if isinstance(match_features_row, dict):
            X = pd.DataFrame([match_features_row])
        elif isinstance(match_features_row, pd.Series):
            X = pd.DataFrame([match_features_row])
        else:
            X = match_features_row

        # Ensure features match MODEL_FEATURES
        X_feats = X[config.MODEL_FEATURES]

        # Load scaler if not already cached
        if not hasattr(self, 'scaler') or self.scaler is None:
            import joblib
            scaler_path = self.models_dir / "scaler.joblib"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)
            else:
                self.scaler = None

        # Scale features using standard scaler only if they are raw (e.g. home_elo > 100)
        is_raw = X_feats['home_elo'].iloc[0] > 100.0 if 'home_elo' in X_feats.columns else True
        if self.scaler is not None and is_raw:
            X_feats_scaled = pd.DataFrame(self.scaler.transform(X_feats), columns=X_feats.columns)
        else:
            X_feats_scaled = X_feats

        # 1. Predict Expected Goals (Regression Ensemble)
        home_goals_preds = {}
        away_goals_preds = {}
        for name in self.model_classes.keys():
            hg = float(self.models['home_goals'][name].predict(X_feats_scaled)[0])
            ag = float(self.models['away_goals'][name].predict(X_feats_scaled)[0])
            
            # Validation: Warn if goals are highly abnormal (less than 0 or more than 10)
            if hg < 0 or hg > 10:
                import warnings
                warnings.warn(f"Anomaly: {name.upper()} predicted {hg} expected goals for home team. Auto-correcting.")
                hg = max(0.1, min(hg, 5.0))
            if ag < 0 or ag > 10:
                import warnings
                warnings.warn(f"Anomaly: {name.upper()} predicted {ag} expected goals for away team. Auto-correcting.")
                ag = max(0.1, min(ag, 5.0))

            # Clip individual predictions to realistic soccer ranges (0.1 to 5.0)
            home_goals_preds[name] = max(0.1, min(hg, 5.0))
            away_goals_preds[name] = max(0.1, min(ag, 5.0))

        expected_home_goals = float(np.mean(list(home_goals_preds.values())))
        expected_away_goals = float(np.mean(list(away_goals_preds.values())))

        # 2. Run Monte Carlo Simulation
        sim_results = self.simulator.simulate_match(expected_home_goals, expected_away_goals)

        # 3. Predict via direct Classifiers (Classification Ensemble)
        outcome_probs = {}
        over_2_5_probs = {}
        btts_probs = {}

        for name in self.model_classes.keys():
            # Outcome: yields [p_away, p_draw, p_home] (0, 1, 2)
            outcome_probs[name] = self.models['outcome'][name].predict_proba(X_feats_scaled)[0]
            # Over/Under: yields [p_under, p_over]
            over_2_5_probs[name] = self.models['over_2_5'][name].predict_proba(X_feats_scaled)[0][1]
            # BTTS: yields [p_no, p_yes]
            btts_probs[name] = self.models['btts'][name].predict_proba(X_feats_scaled)[0][1]

        avg_outcome_prob = np.mean(list(outcome_probs.values()), axis=0) # [p_away, p_draw, p_home]
        avg_over_2_5_prob = float(np.mean(list(over_2_5_probs.values())))
        avg_btts_prob = float(np.mean(list(btts_probs.values())))

        # 4. Blend Direct Classifier probabilities with Monte Carlo probabilities (50/50 blend)
        final_home_win_prob = 0.5 * avg_outcome_prob[2] + 0.5 * sim_results['home_win_prob']
        final_draw_prob = 0.5 * avg_outcome_prob[1] + 0.5 * sim_results['draw_prob']
        final_away_win_prob = 0.5 * avg_outcome_prob[0] + 0.5 * sim_results['away_win_prob']
        
        # Normalize just in case of float precision differences
        prob_sum = final_home_win_prob + final_draw_prob + final_away_win_prob
        final_home_win_prob /= prob_sum
        final_draw_prob /= prob_sum
        final_away_win_prob /= prob_sum

        final_over_2_5_prob = 0.5 * avg_over_2_5_prob + 0.5 * sim_results['over_2_5_prob']
        final_btts_prob = 0.5 * avg_btts_prob + 0.5 * sim_results['btts_prob']

        # Determine Winner & Confidence Score
        probs = [final_away_win_prob, final_draw_prob, final_home_win_prob]
        winner_idx = np.argmax(probs)
        winner_labels = ['Visitante', 'Empate', 'Local']
        winner_pred = winner_labels[winner_idx]
        
        # Confidence score: standard mapping (max prob is 0.33 to 1.0, scale to 0-100%)
        max_prob = probs[winner_idx]
        confidence_percent = int(max_prob * 100)

        # 5. Gather Diagnostic Data
        diagnostics = {
            'home_xg_individual': home_goals_preds,
            'away_xg_individual': away_goals_preds,
            'home_xg_ensemble': expected_home_goals,
            'away_xg_ensemble': expected_away_goals,
            'outcome_probs_individual': {k: v.tolist() for k, v in outcome_probs.items()},
            'outcome_probs_ensemble': avg_outcome_prob.tolist(),
            'monte_carlo_results': sim_results
        }

        # 5. Generate Analyst-Style Explanations
        explanations = self._generate_explanations(X.iloc[0], final_home_win_prob, final_draw_prob, final_away_win_prob)

        return {
            'home_win_prob': final_home_win_prob,
            'draw_prob': final_draw_prob,
            'away_win_prob': final_away_win_prob,
            'predicted_home_goals': expected_home_goals,
            'predicted_away_goals': expected_away_goals,
            'over_2_5_prob': final_over_2_5_prob,
            'under_2_5_prob': 1.0 - final_over_2_5_prob,
            'btts_prob': final_btts_prob,
            'most_probable_score': sim_results['most_probable_score'],
            'confidence_score': confidence_percent,
            'winner_prediction': winner_pred,
            'factors': explanations,
            'diagnostics': diagnostics
        }

    def _generate_explanations(self, row, p_home, p_draw, p_away):
        """Generates bullet points explaining the primary prediction factors."""
        factors = []
        home_name = row['home_team_name']
        away_name = row['away_team_name']
        
        # ELO comparison
        elo_diff = row['home_elo'] - row['away_elo']
        if abs(elo_diff) > 100:
            favored = home_name if elo_diff > 0 else away_name
            factors.append(
                f"**Superioridad en Ranking ELO**: {favored} supera a su rival por {int(abs(elo_diff))} puntos ELO, "
                f"lo cual es un indicador estadístico clave de su ventaja de rendimiento."
            )
            
        # Form comparison
        form_diff = row['home_form'] - row['away_form']
        if abs(form_diff) > 0.4:
            better_form = home_name if form_diff > 0 else away_name
            factors.append(
                f"**Rendimiento Reciente (Forma)**: {better_form} llega en mejor racha y con mayor consistencia en sus últimos partidos "
                f"(forma: {better_form} vs rival)."
            )

        # Offensive statistics
        home_g = row['home_avg_goals_scored']
        away_g = row['away_avg_goals_scored']
        if home_g > 1.8 or away_g > 1.8:
            factors.append(
                f"**Poder Ofensivo**: Ambos equipos muestran altas capacidades de cara al gol. "
                f"{home_name} promedia {home_g:.1f} goles, mientras que {away_name} promedia {away_g:.1f} goles."
            )

        # xG vs Actual Goals
        home_xg_diff = row['home_avg_xg_scored'] - row['home_avg_goals_scored']
        if abs(home_xg_diff) > 0.3:
            eff_str = "está siendo sumamente contundente" if home_xg_diff < 0 else "ha tenido mala suerte y genera más de lo que anota"
            factors.append(
                f"**Eficiencia Ofensiva ({home_name})**: Su xG promedio ({row['home_avg_xg_scored']:.2f}) "
                f"frente a goles anotados ({row['home_avg_goals_scored']:.1f}) indica que {eff_str}."
            )

        # Squad value
        value_diff = row['home_squad_value'] - row['away_squad_value']
        if abs(value_diff) > 150.0:
            richer = home_name if value_diff > 0 else away_name
            factors.append(
                f"**Calidad de Plantilla**: Existe una disparidad económica/técnica significativa. "
                f"La plantilla de {richer} está valorada en {max(row['home_squad_value'], row['away_squad_value']):.0f}M€, "
                f"frente a los {min(row['home_squad_value'], row['away_squad_value']):.0f}M€ de su oponente."
            )

        # Rest days
        rest_diff = row['home_rest_days'] - row['away_rest_days']
        if abs(rest_diff) >= 3:
            rested = home_name if rest_diff > 0 else away_name
            factors.append(
                f"**Factor Cansancio**: {rested} tiene una clara ventaja física al contar con {int(abs(rest_diff))} días más "
                f"de descanso/preparación que su adversario."
            )

        # Default factor if empty
        if len(factors) == 0:
            factors.append(
                f"**Equilibrio Estadístico**: Ambos equipos están parejos en ELO, forma y plantillas. "
                f"La predicción se basa en la ventaja de localía de {home_name} ({row['home_elo']:.0f} ELO)."
            )

        return factors
