import streamlit as st
import pandas as pd
import numpy as np
import json
import sqlite3
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
import joblib
from datetime import datetime

# Add root folder to path to allow importing from other folders
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config
from database.connection import get_connection
from data.processor import prepare_features, get_team_history, calculate_rolling_features, calculate_h2h_features
from models.ensemble import FootballEnsemble
from training.train import train_pipeline
from training.backtest import BacktestEngine

# Set Page Config
st.set_page_config(
    page_title="AI Football Predictor & Monte Carlo Simulator",
    layout="wide",
    page_icon="⚽"
)

# Custom Styling (Dark Glassmorphic Theme)
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    
    /* Headers Styling */
    h1, h2, h3 {
        color: #f8fafc !important;
        font-family: 'Inter', sans-serif;
        font-weight: 700 !important;
    }
    
    /* Custom Card Style */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3), 0 4px 6px -4px rgba(0, 0, 0, 0.3);
        margin-bottom: 20px;
    }
    
    /* Custom Badges */
    .badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-right: 8px;
    }
    .badge-high {
        background-color: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.3);
    }
    .badge-med {
        background-color: rgba(234, 179, 8, 0.15);
        color: #facc15;
        border: 1px solid rgba(234, 179, 8, 0.3);
    }
    .badge-low {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
</style>
""", unsafe_allow_html=True)

# Helper to check if models are trained
def are_models_trained():
    scaler_path = config.MODELS_DIR / "scaler.joblib"
    if not scaler_path.exists():
        return False
    
    # Check if we have models for all targets
    for target in ['outcome', 'home_goals', 'away_goals', 'over_2_5', 'btts']:
        for name in ['rf', 'xgb', 'lgb', 'nn']:
            model_path = config.MODELS_DIR / f"{name}_{target}.joblib"
            if not model_path.exists():
                return False
    return True

# Load models and scaler
@st.cache_resource
def load_prediction_system():
    if not are_models_trained():
        return None, None
    scaler = joblib.load(config.MODELS_DIR / "scaler.joblib")
    ensemble = FootballEnsemble()
    ensemble.load_models()
    return ensemble, scaler

# Fetch data from DB
def fetch_upcoming_matches():
    conn = get_connection()
    query = """
        SELECT m.id, m.date, m.competition,
               t1.name AS home_team, t2.name AS away_team,
               p.home_win_prob, p.draw_prob, p.away_win_prob,
               p.predicted_home_goals, p.predicted_away_goals,
               p.over_2_5_prob, p.under_2_5_prob, p.btts_prob,
               p.most_probable_score, p.confidence_score, p.factors, p.diagnostics
        FROM matches m
        JOIN teams t1 ON m.home_team_id = t1.id
        JOIN teams t2 ON m.away_team_id = t2.id
        LEFT JOIN predictions p ON m.id = p.match_id
        WHERE m.status = 'NS'
        ORDER BY m.date ASC
        LIMIT 20
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df

def render_diagnostics_expander(home_team, away_team, diag):
    if not diag:
        st.info("No hay datos de diagnóstico técnico disponibles para este partido.")
        return
        
    with st.expander("🛠️ Panel de Diagnóstico Técnico (Ingeniería de Modelos)"):
        st.markdown("Este panel revela los resultados internos de cada modelo individual y del simulador físico antes del blending.")
        
        # 1. Expected goals table
        st.markdown("##### 🥅 Predicciones de Expected Goals (goles esperados)")
        xg_data = {
            "Modelo": ["Random Forest", "XGBoost", "LightGBM", "Red Neuronal (MLP)", "Promedio (Ensemble)"],
            f"xG Local ({home_team})": [
                f"{diag['home_xg_individual']['rf']:.2f}",
                f"{diag['home_xg_individual']['xgb']:.2f}",
                f"{diag['home_xg_individual']['lgb']:.2f}",
                f"{diag['home_xg_individual']['nn']:.2f}",
                f"**{diag['home_xg_ensemble']:.2f}**"
            ],
            f"xG Visitante ({away_team})": [
                f"{diag['away_xg_individual']['rf']:.2f}",
                f"{diag['away_xg_individual']['xgb']:.2f}",
                f"{diag['away_xg_individual']['lgb']:.2f}",
                f"{diag['away_xg_individual']['nn']:.2f}",
                f"**{diag['away_xg_ensemble']:.2f}**"
            ]
        }
        st.table(pd.DataFrame(xg_data))
        
        # 2. Probability distributions
        st.markdown("##### 🔮 Distribución de Probabilidades del Resultado (Local / Empate / Visitante)")
        
        p_h_blend = 0.5 * diag['outcome_probs_ensemble'][2] + 0.5 * diag['monte_carlo_results']['home_win_prob']
        p_d_blend = 0.5 * diag['outcome_probs_ensemble'][1] + 0.5 * diag['monte_carlo_results']['draw_prob']
        p_a_blend = 0.5 * diag['outcome_probs_ensemble'][0] + 0.5 * diag['monte_carlo_results']['away_win_prob']
        # Normalize
        s = p_h_blend + p_d_blend + p_a_blend
        p_h_blend /= s
        p_d_blend /= s
        p_a_blend /= s

        probs_data = {
            "Modelo": ["Random Forest", "XGBoost", "LightGBM", "Red Neuronal (MLP)", "Promedio Ensemble (Directo)", "Simulador Monte Carlo", "Blending Final (50/50)"],
            "Local (%)": [
                f"{diag['outcome_probs_individual']['rf'][2]*100:.1f}%",
                f"{diag['outcome_probs_individual']['xgb'][2]*100:.1f}%",
                f"{diag['outcome_probs_individual']['lgb'][2]*100:.1f}%",
                f"{diag['outcome_probs_individual']['nn'][2]*100:.1f}%",
                f"{diag['outcome_probs_ensemble'][2]*100:.1f}%",
                f"{diag['monte_carlo_results']['home_win_prob']*100:.1f}%",
                f"**{p_h_blend*100:.1f}%**"
            ],
            "Empate (%)": [
                f"{diag['outcome_probs_individual']['rf'][1]*100:.1f}%",
                f"{diag['outcome_probs_individual']['xgb'][1]*100:.1f}%",
                f"{diag['outcome_probs_individual']['lgb'][1]*100:.1f}%",
                f"{diag['outcome_probs_individual']['nn'][1]*100:.1f}%",
                f"{diag['outcome_probs_ensemble'][1]*100:.1f}%",
                f"{diag['monte_carlo_results']['draw_prob']*100:.1f}%",
                f"**{p_d_blend*100:.1f}%**"
            ],
            "Visitante (%)": [
                f"{diag['outcome_probs_individual']['rf'][0]*100:.1f}%",
                f"{diag['outcome_probs_individual']['xgb'][0]*100:.1f}%",
                f"{diag['outcome_probs_individual']['lgb'][0]*100:.1f}%",
                f"{diag['outcome_probs_individual']['nn'][0]*100:.1f}%",
                f"{diag['outcome_probs_ensemble'][0]*100:.1f}%",
                f"{diag['monte_carlo_results']['away_win_prob']*100:.1f}%",
                f"**{p_a_blend*100:.1f}%**"
            ]
        }
        st.table(pd.DataFrame(probs_data))

# Main Title & Subheader
st.title("⚽ Plataforma de Predicción de Fútbol IA")
st.subheader("Predicciones de precisión mediante Redes Neuronales, Gradient Boosting y Simulación Monte Carlo")

# Check model training status
models_trained = are_models_trained()

# Sidebar Setup
st.sidebar.image("https://img.icons8.com/isometric/100/soccer-ball.png", width=80)
st.sidebar.title("Menú Principal")
menu_selection = st.sidebar.radio(
    "Selecciona una sección:",
    ["🔮 Predicciones del Día", "⚽ Simulador de Partidos", "📈 Backtesting Histórico", "🎯 Rendimiento del Modelo"]
)

# Sidebar Training trigger
st.sidebar.markdown("---")
st.sidebar.subheader("Operaciones")
if st.sidebar.button("⚙️ Re-entrenar Modelos (Auto)"):
    with st.spinner("Ejecutando pipeline de entrenamiento completo. Esto puede tardar unos segundos..."):
        try:
            train_pipeline()
            st.cache_resource.clear()
            st.sidebar.success("¡Entrenamiento y predicciones actualizados con éxito!")
            st.rerun()
        except Exception as e:
            st.sidebar.error(f"Error en entrenamiento: {str(e)}")

# Add database status inside sidebar
conn = get_connection()
cursor = conn.cursor()
try:
    cursor.execute("SELECT COUNT(*) FROM matches WHERE status='FT'")
    hist_count = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM matches WHERE status='NS'")
    up_count = cursor.fetchone()[0]
    st.sidebar.info(f"Base de datos:\n- Partidos Históricos: {hist_count}\n- Próximos Partidos: {up_count}")
except sqlite3.OperationalError:
    st.sidebar.warning("Base de datos no inicializada. Por favor re-entrena.")
conn.close()

# ----------------- SECTION 1: UPCOMING PREDICTIONS -----------------
if menu_selection == "🔮 Predicciones del Día":
    st.header("🔮 Pronósticos para la Próxima Fecha")
    
    if not models_trained:
        st.warning("⚠️ Los modelos aún no han sido entrenados. Por favor, haz clic en 'Re-entrenar Modelos' en la barra lateral para inicializar el sistema.")
    else:
        upcoming_df = fetch_upcoming_matches()
        
        if len(upcoming_df) == 0:
            st.info("No hay próximos encuentros programados sin disputar ('NS') en la base de datos.")
        else:
            for idx, row in upcoming_df.iterrows():
                # Extract variables
                home_team = row['home_team']
                away_team = row['away_team']
                comp = row['competition']
                date = row['date']
                
                # Check if predictions are loaded
                if pd.isna(row['home_win_prob']):
                    st.warning(f"No hay predicciones generadas para {home_team} vs {away_team}.")
                    continue
                
                p_h = row['home_win_prob']
                p_d = row['draw_prob']
                p_a = row['away_win_prob']
                pred_h_g = row['predicted_home_goals']
                pred_a_g = row['predicted_away_goals']
                conf = row['confidence_score']
                score = row['most_probable_score']
                over = row['over_2_5_prob']
                btts = row['btts_prob']
                factors = json.loads(row['factors']) if row['factors'] else []
                
                # Determine winner label
                if p_h > p_d and p_h > p_a:
                    winner_text = f"Victoria de {home_team}"
                elif p_a > p_h and p_a > p_d:
                    winner_text = f"Victoria de {away_team}"
                else:
                    winner_text = "Empate"

                # Define Badge style
                if conf >= 55:
                    badge_html = f'<span class="badge badge-high">Confianza Alta ({conf}%)</span>'
                elif conf >= 45:
                    badge_html = f'<span class="badge badge-med">Confianza Media ({conf}%)</span>'
                else:
                    badge_html = f'<span class="badge badge-low">Confianza Baja ({conf}%)</span>'

                # HTML Visual Card
                st.markdown(f"""
                <div class="glass-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 12px;">
                        <span style="font-size:0.85rem; color:#94a3b8; font-weight:600;">🏆 {comp} &nbsp;|&nbsp; 📅 {date}</span>
                        {badge_html}
                    </div>
                    <div style="display:flex; justify-content:space-between; align-items:center; text-align:center; padding: 10px 0;">
                        <div style="flex:1; font-size:1.35rem; font-weight:700;">🏠 {home_team}</div>
                        <div style="flex:0.6; font-size:2.2rem; font-weight:800; color:#38bdf8;">{pred_h_g:.1f} - {pred_a_g:.1f}</div>
                        <div style="flex:1; font-size:1.35rem; font-weight:700;">✈️ {away_team}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Interactive layout for odds and secondary predictions
                cols = st.columns([2, 1, 1, 1.5])
                
                with cols[0]:
                    # Win Probabilities visual bar
                    st.markdown("**Probabilidades del Resultado:**")
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        y=[''], x=[p_h], name=f'Local ({p_h*100:.1f}%)', orientation='h', 
                        marker=dict(color='rgba(56, 189, 248, 0.85)')
                    ))
                    fig.add_trace(go.Bar(
                        y=[''], x=[p_d], name=f'Empate ({p_d*100:.1f}%)', orientation='h', 
                        marker=dict(color='rgba(148, 163, 184, 0.6)')
                    ))
                    fig.add_trace(go.Bar(
                        y=[''], x=[p_a], name=f'Visitante ({p_a*100:.1f}%)', orientation='h', 
                        marker=dict(color='rgba(239, 68, 68, 0.85)')
                    ))
                    fig.update_layout(
                        barmode='stack', height=80, margin=dict(l=0, r=0, t=0, b=0),
                        showlegend=True, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        xaxis=dict(showgrid=False, showticklabels=False), yaxis=dict(showgrid=False)
                    )
                    st.plotly_chart(fig, use_container_width=True, key=f"prob_chart_{row['id']}")

                with cols[1]:
                    st.metric("Marcador Probable", f"{score}", f"prob: {row.get('score_probability', 0.12)*100:.1f}%")
                
                with cols[2]:
                    # Over/Under 2.5
                    over_label = "Más 2.5" if over > 0.5 else "Menos 2.5"
                    st.metric("Línea Goles Over/Under", over_label, f"Over {over*100:.0f}%")
                    
                with cols[3]:
                    # BTTS
                    btts_label = "Sí (BTTS)" if btts > 0.5 else "No (BTTS)"
                    st.metric("Ambos Anotan", btts_label, f"Sí: {btts*100:.0f}%")

                # Analyst explanations
                with st.expander("🔍 Factores clave del análisis estadístico"):
                    for factor in factors:
                        st.markdown(f"- {factor}")
                
                # Technical Diagnostics Section
                try:
                    diag = json.loads(row['diagnostics']) if row['diagnostics'] else None
                    render_diagnostics_expander(home_team, away_team, diag)
                except Exception as e:
                    pass
                st.markdown("---")

# ----------------- SECTION 2: MATCH SIMULATOR -----------------
elif menu_selection == "⚽ Simulador de Partidos":
    st.header("⚽ Simulador Interactivo Monte Carlo")
    st.markdown("Configura los parámetros de ambos equipos y simula un encuentro cara a cara basado en **100,000 iteraciones**.")
    
    if not models_trained:
        st.warning("⚠️ Debes entrenar los modelos antes de poder simular partidos.")
    else:
        ensemble, scaler = load_prediction_system()
        
        # Get list of teams from DB
        conn = get_connection()
        teams_df = pd.read_sql("SELECT * FROM teams", conn)
        conn.close()
        
        team_names = sorted(teams_df['name'].tolist())
        
        col_select1, col_select2 = st.columns(2)
        with col_select1:
            home_team = st.selectbox("Equipo Local:", team_names, index=0)
        with col_select2:
            away_team = st.selectbox("Equipo Visitante:", team_names, index=min(1, len(team_names)-1))
            
        if home_team == away_team:
            st.error("Por favor, selecciona dos equipos diferentes.")
        else:
            # Load default parameters for selected teams
            home_info = teams_df[teams_df['name'] == home_team].iloc[0]
            away_info = teams_df[teams_df['name'] == away_team].iloc[0]
            
            # Draw parameters UI
            col_params1, col_params2 = st.columns(2)
            
            with col_params1:
                st.subheader(f"Configuración {home_team}")
                h_elo = st.slider("Rating ELO (Local):", 1200.0, 2200.0, float(home_info['elo']), step=5.0)
                h_val = st.slider("Valor Plantilla (M€, Local):", 50.0, 1500.0, float(home_info['squad_value']), step=10.0)
                h_rest = st.slider("Días de Descanso (Local):", 2, 14, 7)
                h_inj = st.slider("Bajas por Lesión (Local):", 0, 8, 2)
                
            with col_params2:
                st.subheader(f"Configuración {away_team}")
                a_elo = st.slider("Rating ELO (Visitante):", 1200.0, 2200.0, float(away_info['elo']), step=5.0)
                a_val = st.slider("Valor Plantilla (M€, Visitante):", 50.0, 1500.0, float(away_info['squad_value']), step=10.0)
                a_rest = st.slider("Días de Descanso (Visitante):", 2, 14, 7)
                a_inj = st.slider("Bajas por Lesión (Visitante):", 0, 8, 2)
            
            # Fetch historical database matches to calculate form rolling stats automatically for simulation
            conn = get_connection()
            all_matches = pd.read_sql("SELECT * FROM matches ORDER BY date ASC", conn)
            conn.close()
            
            # Calculate rolling features based on DB state up to today
            today_str = datetime.now().strftime("%Y-%m-%d")
            home_history = get_team_history(home_info['id'], all_matches, today_str)
            away_history = get_team_history(away_info['id'], all_matches, today_str)
            
            home_stats = calculate_rolling_features(home_info['id'], home_history)
            away_stats = calculate_rolling_features(away_info['id'], away_history)
            h2h_home, h2h_draw, h2h_away = calculate_h2h_features(home_info['id'], away_info['id'], all_matches, today_str)
            
            # Assemble feature record
            sim_features = {
                'home_elo': h_elo,
                'away_elo': a_elo,
                'home_form': home_stats['form'],
                'away_form': away_stats['form'],
                'home_avg_goals_scored': home_stats['avg_goals_scored'],
                'home_avg_goals_conceded': home_stats['avg_goals_conceded'],
                'away_avg_goals_scored': away_stats['avg_goals_scored'],
                'away_avg_goals_conceded': away_stats['avg_goals_conceded'],
                'home_avg_xg_scored': home_stats['avg_xg_scored'],
                'home_avg_xg_conceded': home_stats['avg_xg_conceded'],
                'away_avg_xg_scored': away_stats['avg_xg_scored'],
                'away_avg_xg_conceded': away_stats['avg_xg_conceded'],
                'home_avg_shots_on_target': home_stats['avg_shots_on_target'],
                'away_avg_shots_on_target': away_stats['avg_shots_on_target'],
                'home_avg_possession': home_stats['avg_possession'],
                'away_avg_possession': away_stats['avg_possession'],
                'home_rest_days': h_rest,
                'away_rest_days': a_rest,
                'home_squad_value': h_val,
                'away_squad_value': a_val,
                'h2h_home_wins_ratio': h2h_home,
                'h2h_draws_ratio': h2h_draw,
                'h2h_away_wins_ratio': h2h_away,
                
                # Metadata needed for explanations
                'home_team_name': home_team,
                'away_team_name': away_team
            }
            
            # Run Simulation Button
            if st.button("🚀 Ejecutar Simulación Monte Carlo", use_container_width=True):
                # Prepare features DataFrame
                X = pd.DataFrame([sim_features])
                
                # Scale features
                X_feats = X[config.MODEL_FEATURES]
                X_scaled = pd.DataFrame(scaler.transform(X_feats), columns=X_feats.columns)
                
                # Add metadata back for explanation generation
                X_scaled['home_team_name'] = home_team
                X_scaled['away_team_name'] = away_team
                
                # Predict
                pred = ensemble.predict_match(X_scaled.iloc[0].to_dict())
                
                # Display visual results
                st.markdown("### 📊 Resultado de la Simulación")
                
                col_res1, col_res2, col_res3 = st.columns([1, 1.2, 1])
                
                # Large score representation
                with col_res2:
                    st.markdown(f"""
                    <div class="glass-card" style="text-align: center;">
                        <span style="font-size:0.9rem; color:#94a3b8; font-weight:600;">MARCADOR IA ESTIMADO</span>
                        <div style="font-size:4rem; font-weight:800; color:#38bdf8; margin: 10px 0;">
                            {pred['predicted_home_goals']:.1f} - {pred['predicted_away_goals']:.1f}
                        </div>
                        <span style="font-size:1.2rem; font-weight:700;">{pred['winner_prediction']} es favorito</span><br>
                        <span class="badge badge-high" style="margin-top:8px;">Confianza: {pred['confidence_score']}%</span>
                    </div>
                    """, unsafe_allow_html=True)
                
                col_plots1, col_plots2 = st.columns(2)
                
                # 3-way distribution donut chart
                with col_plots1:
                    st.markdown("#### Distribución de Probabilidad")
                    labels = [f'Victoria {home_team}', 'Empate', f'Victoria {away_team}']
                    values = [pred['home_win_prob'], pred['draw_prob'], pred['away_win_prob']]
                    
                    fig = go.Figure(data=[go.Pie(
                        labels=labels, values=values, hole=.4,
                        marker=dict(colors=['#38bdf8', '#94a3b8', '#ef4444'])
                    )])
                    fig.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#e2e8f0'), height=320, margin=dict(t=30, b=0, l=0, r=0)
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col_plots2:
                    st.markdown("#### Líneas y Ambos Equipos Anotan")
                    
                    metric_data = {
                        "Over 2.5 Goles": f"{pred['over_2_5_prob']*100:.1f}%",
                        "Under 2.5 Goles": f"{pred['under_2_5_prob']*100:.1f}%",
                        "Ambos Anotan (Sí)": f"{pred['btts_prob']*100:.1f}%",
                        "Marcador Frecuente": f"{pred['most_probable_score']}"
                    }
                    
                    # Style it in a nice table
                    df_metrics = pd.DataFrame(list(metric_data.items()), columns=["Mercado", "Probabilidad / Resultado"])
                    st.table(df_metrics)
                    
                # Explanation
                st.markdown("#### 🔍 Factores de Apoyo de la Simulación")
                for factor in pred['factors']:
                    st.markdown(f"- {factor}")
                
                # Technical Diagnostics Section
                render_diagnostics_expander(home_team, away_team, pred.get('diagnostics'))

# ----------------- SECTION 3: BACKTESTING -----------------
elif menu_selection == "📈 Backtesting Histórico":
    st.header("📈 Backtesting de Estrategias de Apuesta")
    st.markdown("Simula el rendimiento financiero de un capital inicial de **$1,000** apostando a partidos históricos del conjunto de test utilizando dos estrategias:")
    st.markdown("1. **Flat Betting**: Apuesta una cantidad fija de $10 en cada partido con valor estimado.")
    st.markdown("2. **Criterio de Kelly Fraccionado (0.25)**: Ajusta la apuesta dinámicamente según la ventaja matemática (edge) y cuotas.")
    
    if not models_trained:
        st.warning("⚠️ Debes entrenar los modelos antes de poder simular el Backtesting.")
    else:
        # Check if backtest is in session state to avoid recalculating on click
        if 'backtest_results' not in st.session_state:
            with st.spinner("Ejecutando simulación de apuestas sobre la base de datos histórica..."):
                engine = BacktestEngine(initial_bankroll=1000.0, edge_threshold=0.05)
                st.session_state['backtest_results'] = engine.run_backtest(test_fraction=0.3)
                
        res = st.session_state['backtest_results']
        
        if "error" in res:
            st.error(res["error"])
        else:
            # Visual Cards for Metrics
            col_metric1, col_metric2, col_metric3, col_metric4 = st.columns(4)
            with col_metric1:
                st.metric("Total Partidos Analizados", res['total_matches'])
            with col_metric2:
                st.metric("Apuestas Realizadas (Con Edge > 5%)", res['total_bets'])
            with col_metric3:
                st.metric("Tasa de Acierto (Win Rate)", f"{res['win_rate']*100:.1f}%")
            with col_metric4:
                st.metric("Retorno de Inversión (ROI Flat)", f"{res['flat_roi']*100:.1f}%")

            # Bankroll comparison cards
            st.markdown("---")
            col_bank1, col_bank2 = st.columns(2)
            with col_bank1:
                st.markdown(f"""
                <div class="glass-card" style="border-left: 5px solid #38bdf8;">
                    <div class="card-title">BANCO FINAL - FLAT BETTING ($10)</div>
                    <div class="card-value">${res['flat_final_bankroll']:.2f}</div>
                    <div style="color: {'#4ade80' if res['flat_final_bankroll'] >= 1000 else '#f87171'}; font-weight:600;">
                        Rentabilidad: {((res['flat_final_bankroll'] - 1000)/1000)*100:.1f}% | Max Drawdown: {res['flat_max_drawdown']*100:.1f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with col_bank2:
                st.markdown(f"""
                <div class="glass-card" style="border-left: 5px solid #22c55e;">
                    <div class="card-title">BANCO FINAL - CRITERIO DE KELLY FRACCIONADO</div>
                    <div class="card-value">${res['kelly_final_bankroll']:.2f}</div>
                    <div style="color: {'#4ade80' if res['kelly_final_bankroll'] >= 1000 else '#f87171'}; font-weight:600;">
                        Rentabilidad: {((res['kelly_final_bankroll'] - 1000)/1000)*100:.1f}% | Max Drawdown: {res['kelly_max_drawdown']*100:.1f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)

            # Bankroll growth chart
            st.markdown("#### Evolución de Fondos (Bankroll)")
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=res['dates'], y=res['bankroll_history_flat'], 
                name="Flat Betting ($10)", line=dict(color='#38bdf8', width=2.5)
            ))
            fig.add_trace(go.Scatter(
                x=res['dates'], y=res['bankroll_history_kelly'], 
                name="Kelly Fraccionado (0.25)", line=dict(color='#22c55e', width=2.5)
            ))
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.5)',
                font=dict(color='#e2e8f0'), height=400,
                xaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)'),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="Capital ($)")
            )
            st.plotly_chart(fig, use_container_width=True)

            # Detail bets table
            st.markdown("#### Detalle de Apuestas Realizadas (Últimas 15)")
            bets_df = pd.DataFrame(res['history'])
            if len(bets_df) > 0:
                # Filter to bets actually placed
                bets_placed = bets_df[bets_df['bet_placed'] == True].tail(15)
                
                # Format columns
                bets_placed['edge'] = bets_placed['edge'].apply(lambda x: f"+{x*100:.1f}%")
                bets_placed['flat_bankroll'] = bets_placed['flat_bankroll'].apply(lambda x: f"${x:.2f}")
                bets_placed['kelly_bankroll'] = bets_placed['kelly_bankroll'].apply(lambda x: f"${x:.2f}")
                bets_placed['win'] = bets_placed['win'].apply(lambda x: "✅ Acierto" if x else "❌ Fallo")
                
                st.dataframe(
                    bets_placed[['date', 'home', 'away', 'outcome', 'pred_winner', 'odds', 'edge', 'win', 'flat_bankroll', 'kelly_bankroll']],
                    use_container_width=True
                )

# ----------------- SECTION 4: METRICS COMPARISON -----------------
elif menu_selection == "🎯 Rendimiento del Modelo":
    st.header("🎯 Métricas de Rendimiento Evaluadas")
    st.markdown("Comparativa de métricas de clasificación en el conjunto de test (Accuracy, Precision, Recall, F1 Score) para predecir el resultado (Local / Empate / Visitante).")
    
    conn = get_connection()
    metrics_df = pd.read_sql("SELECT * FROM model_metrics", conn)
    conn.close()
    
    if len(metrics_df) == 0:
        st.info("No se han guardado métricas de modelos en la base de datos. Por favor re-entrena los modelos.")
    else:
        st.markdown("### Comparativa Visual")
        
        # Melt dataframe to make it suitable for Plotly grouped bar
        melted_class = pd.melt(
            metrics_df, 
            id_vars=['model_name'], 
            value_vars=['accuracy', 'precision', 'recall', 'f1', 'log_loss', 'brier_score'], 
            var_name='Métrica', 
            value_name='Valor'
        )
        
        # Map Metric Names for visual polish
        metric_map = {
            'accuracy': 'Accuracy',
            'precision': 'Precision (Macro)',
            'recall': 'Recall (Macro)',
            'f1': 'F1 Score (Macro)',
            'log_loss': 'Log Loss',
            'brier_score': 'Brier Score'
        }
        melted_class['Métrica'] = melted_class['Métrica'].map(metric_map)

        st.markdown("#### 📊 Métricas de Clasificación y Calibración (Menor Log Loss / Brier Score es mejor)")
        fig_class = px.bar(
            melted_class, 
            x='model_name', 
            y='Valor', 
            color='Métrica', 
            barmode='group',
            color_discrete_sequence=['#38bdf8', '#818cf8', '#a78bfa', '#34d399', '#f87171', '#fb923c']
        )
        fig_class.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.5)',
            font=dict(color='#e2e8f0'), height=450,
            xaxis=dict(title="Modelo", showgrid=False),
            yaxis=dict(title="Puntuación", showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        )
        st.plotly_chart(fig_class, use_container_width=True)

        # Regression Metrics visual plot (MAE and RMSE)
        st.markdown("#### 🥅 Métricas de Error en Goles (Menor MAE / RMSE es mejor)")
        melted_reg = pd.melt(
            metrics_df, 
            id_vars=['model_name'], 
            value_vars=['mae_goals', 'rmse_goals'], 
            var_name='Métrica', 
            value_name='Goles'
        )
        melted_reg['Métrica'] = melted_reg['Métrica'].map({'mae_goals': 'MAE (Goles)', 'rmse_goals': 'RMSE (Goles)'})

        fig_reg = px.bar(
            melted_reg, 
            x='model_name', 
            y='Goles', 
            color='Métrica', 
            barmode='group',
            color_discrete_sequence=['#fb7185', '#fda4af']
        )
        fig_reg.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(15, 23, 42, 0.5)',
            font=dict(color='#e2e8f0'), height=350,
            xaxis=dict(title="Modelo", showgrid=False),
            yaxis=dict(title="Error (Goles)", showgrid=True, gridcolor='rgba(255,255,255,0.05)')
        )
        st.plotly_chart(fig_reg, use_container_width=True)

        st.markdown("### Tabla de Resultados Completos")
        # Rename columns for presentation
        presentation_df = metrics_df.copy()
        presentation_df.columns = ["ID", "Modelo", "Objetivo", "Accuracy", "Precision", "Recall", "F1 Score", "MAE Goles", "RMSE Goles", "Log Loss", "Brier Score", "Fecha Actualización"]
        st.dataframe(
            presentation_df[["Modelo", "Objetivo", "Accuracy", "Precision", "Recall", "F1 Score", "MAE Goles", "RMSE Goles", "Log Loss", "Brier Score", "Fecha Actualización"]], 
            use_container_width=True
        )
        
        st.markdown("""
        > [!NOTE]
        > El **Ensemble** combina las probabilidades predictivas de Random Forest, XGBoost, LightGBM y la Red Neuronal, 
        > logrando regularizar errores individuales y optimizar el F1-Score macro para resultados complejos (especialmente los empates, 
        > que suelen ser difíciles de predecir por modelos individuales).
        """)
