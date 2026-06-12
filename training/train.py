import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, mean_absolute_error, mean_squared_error, log_loss

import config
from database.connection import get_connection
from data.processor import prepare_features
from models.ensemble import FootballEnsemble

def train_pipeline():
    print("Starting Football Prediction ML Pipeline...")
    
    # 1. Feature Engineering
    historical_df, upcoming_df = prepare_features()
    
    if len(historical_df) == 0:
        print("Error: No historical matches found in database. Seed the database first.")
        return

    print(f"Historical matches loaded: {len(historical_df)}")
    print(f"Upcoming fixtures found: {len(upcoming_df)}")

    # 2. Split Features and Targets
    X = historical_df[config.MODEL_FEATURES]
    
    y_dict = {
        'outcome': historical_df['outcome'],
        'home_goals': historical_df['home_goals'],
        'away_goals': historical_df['away_goals'],
        'over_2_5': historical_df['over_2_5'],
        'btts': historical_df['btts']
    }

    # 3. Scale Features
    # Save the scaler to disk for inference use later
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    scaler_path = config.MODELS_DIR / "scaler.joblib"
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")

    # 4. Train-Test Split for metric evaluation
    X_train, X_test, y_train_dict, y_test_dict = train_test_split_dict(X_scaled, y_dict)
    
    # 5. Train the Ensemble
    ensemble = FootballEnsemble()
    # Train on full dataset for maximum accuracy, but we will evaluate on test split first
    ensemble.train(X_train, y_train_dict)
    
    # Evaluate models on test set and save metrics
    evaluate_and_save_metrics(ensemble, X_test, y_test_dict)
    
    # Re-train on full historical dataset for production predictions
    print("Re-training ensemble on full historical dataset...")
    ensemble.train(X_scaled, y_dict)
    
    # 6. Predict upcoming fixtures
    if len(upcoming_df) > 0:
        print(f"Generating predictions for {len(upcoming_df)} upcoming matches...")
        conn = get_connection()
        cursor = conn.cursor()
        
        # Scale upcoming features
        X_upcoming = upcoming_df[config.MODEL_FEATURES]
        X_upcoming_scaled = pd.DataFrame(scaler.transform(X_upcoming), columns=X_upcoming.columns)
        
        for idx, row in upcoming_df.iterrows():
            match_id = int(row['match_id'])
            
            # Predict
            pred_features = X_upcoming_scaled.iloc[[upcoming_df.index.get_loc(idx)]]
            
            # Prepare scaled input row with metadata
            scaled_row = pred_features.copy()
            scaled_row['home_team_name'] = row['home_team_name']
            scaled_row['away_team_name'] = row['away_team_name']
            
            pred = ensemble.predict_match(scaled_row.iloc[0].to_dict())
            
            # Save or update predictions in DB
            factors_json = json_dumps_helpers(pred['factors'])
            diagnostics_json = json_dumps_helpers(pred['diagnostics'])
            
            cursor.execute("""
                INSERT INTO predictions (
                    match_id, home_win_prob, draw_prob, away_win_prob, 
                    predicted_home_goals, predicted_away_goals, 
                    over_2_5_prob, under_2_5_prob, btts_prob, 
                    most_probable_score, confidence_score, factors, diagnostics
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(match_id) DO UPDATE SET
                    home_win_prob = excluded.home_win_prob,
                    draw_prob = excluded.draw_prob,
                    away_win_prob = excluded.away_win_prob,
                    predicted_home_goals = excluded.predicted_home_goals,
                    predicted_away_goals = excluded.predicted_away_goals,
                    over_2_5_prob = excluded.over_2_5_prob,
                    under_2_5_prob = excluded.under_2_5_prob,
                    btts_prob = excluded.btts_prob,
                    most_probable_score = excluded.most_probable_score,
                    confidence_score = excluded.confidence_score,
                    factors = excluded.factors,
                    diagnostics = excluded.diagnostics
            """, (
                match_id, pred['home_win_prob'], pred['draw_prob'], pred['away_win_prob'],
                pred['predicted_home_goals'], pred['predicted_away_goals'],
                pred['over_2_5_prob'], pred['under_2_5_prob'], pred['btts_prob'],
                pred['most_probable_score'], pred['confidence_score'], factors_json, diagnostics_json
            ))
            
        conn.commit()
        conn.close()
        print("Predictions successfully written to database.")
        
    print("Training pipeline finished successfully.")

def train_test_split_dict(X, y_dict, test_size=0.2, random_state=42):
    """Utility to perform a coordinated split across multiple targets."""
    train_idx, test_idx = train_test_split(
        np.arange(len(X)), 
        test_size=test_size, 
        random_state=random_state
    )
    
    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    
    y_train_dict = {}
    y_test_dict = {}
    for key, y in y_dict.items():
        y_train_dict[key] = y.iloc[train_idx]
        y_test_dict[key] = y.iloc[test_idx]
        
    return X_train, X_test, y_train_dict, y_test_dict

def evaluate_and_save_metrics(ensemble, X_test, y_test_dict):
    """Evaluates the models and writes metrics to the SQLite DB."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Reset existing metrics
    cursor.execute("DELETE FROM model_metrics")
    
    y_test_outcome = y_test_dict['outcome'].values.astype(int)
    y_test_hg = y_test_dict['home_goals'].values
    y_test_ag = y_test_dict['away_goals'].values
    
    # One-hot true outcomes for Brier Score calculation
    y_true_onehot = np.eye(3)[y_test_outcome]
    
    # 1. Evaluate individual models for match outcome
    for name in ensemble.model_classes.keys():
        model_inst = ensemble.models['outcome'][name]
        preds = model_inst.predict(X_test)
        probs = model_inst.predict_proba(X_test)
        
        acc = accuracy_score(y_test_outcome, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test_outcome, preds, average='macro', zero_division=0)
        
        # Calculate Log Loss and Brier Score
        loss = log_loss(y_test_outcome, probs, labels=[0, 1, 2])
        brier = np.mean(np.sum((probs - y_true_onehot)**2, axis=1))
        
        # Calculate goal regressor metrics
        hg_preds = ensemble.models['home_goals'][name].predict(X_test)
        ag_preds = ensemble.models['away_goals'][name].predict(X_test)
        
        # Clip predicted goals to realistic ranges to prevent evaluation outliers
        hg_preds = np.clip(hg_preds, 0.1, 5.0)
        ag_preds = np.clip(ag_preds, 0.1, 5.0)
        
        mae_home = mean_absolute_error(y_test_hg, hg_preds)
        rmse_home = np.sqrt(mean_squared_error(y_test_hg, hg_preds))
        
        mae_away = mean_absolute_error(y_test_ag, ag_preds)
        rmse_away = np.sqrt(mean_squared_error(y_test_ag, ag_preds))
        
        mae_goals = (mae_home + mae_away) / 2.0
        rmse_goals = (rmse_home + rmse_away) / 2.0
        
        cursor.execute("""
            INSERT INTO model_metrics (model_name, target, accuracy, precision, recall, f1, mae_goals, rmse_goals, log_loss, brier_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (name.upper(), 'outcome', float(acc), float(prec), float(rec), float(f1), float(mae_goals), float(rmse_goals), float(loss), float(brier)))

    # 2. Evaluate Ensemble (blended predictions)
    ensemble_probs = []
    for name in ensemble.model_classes.keys():
        ensemble_probs.append(ensemble.models['outcome'][name].predict_proba(X_test))
        
    avg_probs = np.mean(ensemble_probs, axis=0)
    final_preds = np.argmax(avg_probs, axis=1) # 0 = Away, 1 = Draw, 2 = Home

    acc = accuracy_score(y_test_outcome, final_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test_outcome, final_preds, average='macro', zero_division=0)
    
    # Calculate Ensemble Log Loss and Brier Score
    loss = log_loss(y_test_outcome, avg_probs, labels=[0, 1, 2])
    brier = np.mean(np.sum((avg_probs - y_true_onehot)**2, axis=1))
    
    # Calculate Ensemble goal regressor metrics
    hg_ensemble_preds = np.mean([ensemble.models['home_goals'][n].predict(X_test) for n in ensemble.model_classes.keys()], axis=0)
    ag_ensemble_preds = np.mean([ensemble.models['away_goals'][n].predict(X_test) for n in ensemble.model_classes.keys()], axis=0)
    
    # Clip
    hg_ensemble_preds = np.clip(hg_ensemble_preds, 0.1, 5.0)
    ag_ensemble_preds = np.clip(ag_ensemble_preds, 0.1, 5.0)
    
    mae_home = mean_absolute_error(y_test_hg, hg_ensemble_preds)
    rmse_home = np.sqrt(mean_squared_error(y_test_hg, hg_ensemble_preds))
    
    mae_away = mean_absolute_error(y_test_ag, ag_ensemble_preds)
    rmse_away = np.sqrt(mean_squared_error(y_test_ag, ag_ensemble_preds))
    
    mae_goals = (mae_home + mae_away) / 2.0
    rmse_goals = (rmse_home + rmse_away) / 2.0
    
    cursor.execute("""
        INSERT INTO model_metrics (model_name, target, accuracy, precision, recall, f1, mae_goals, rmse_goals, log_loss, brier_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, ('ENSEMBLE', 'outcome', float(acc), float(prec), float(rec), float(f1), float(mae_goals), float(rmse_goals), float(loss), float(brier)))
    
    conn.commit()
    conn.close()
    print("Model metrics saved to database.")

def json_dumps_helpers(obj):
    import json
    return json.dumps(obj)

if __name__ == "__main__":
    train_pipeline()
