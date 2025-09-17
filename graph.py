import streamlit as st
import json
from datetime import datetime
import random

# Configuration de la page
st.set_page_config(
    page_title="🏁 F1 Race Predictor",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #FF1E1E;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-winner {
        background: linear-gradient(90deg, #FFD700, #FFA500);
        padding: 1rem;
        border-radius: 0.5rem;
        color: black;
        font-weight: bold;
        text-align: center;
        margin: 1rem 0;
    }
    .pilot-card {
        background-color: #f0f2f6;
        padding: 0.8rem;
        border-radius: 0.5rem;
        border-left: 4px solid #FF1E1E;
        margin: 0.3rem 0;
    }
</style>
""", unsafe_allow_html=True)

class SimpleF1Predictor:
    def __init__(self):
        # Données F1 2024
        self.pilot_names = {
            1: "Max Verstappen", 44: "Lewis Hamilton", 16: "Charles Leclerc",
            11: "Sergio Perez", 55: "Carlos Sainz", 63: "George Russell",
            4: "Lando Norris", 81: "Oscar Piastri", 14: "Fernando Alonso",
            18: "Lance Stroll", 31: "Esteban Ocon", 10: "Pierre Gasly",
            77: "Valtteri Bottas", 24: "Zhou Guanyu", 20: "Kevin Magnussen",
            27: "Nico Hulkenberg", 23: "Alex Albon", 2: "Logan Sargeant",
            22: "Yuki Tsunoda", 3: "Daniel Ricciardo"
        }
        
        self.constructor_names = {
            1: "Red Bull Racing", 2: "Ferrari", 3: "Mercedes", 4: "McLaren",
            5: "Alpine", 6: "Aston Martin", 7: "RB", 8: "Kick Sauber",
            9: "Haas", 10: "Williams"
        }
        
        self.circuits = [
            "Monaco", "Silverstone", "Spa-Francorchamps", "Monza", "Suzuka",
            "Austin", "Interlagos", "Bahrain", "Jeddah", "Melbourne"
        ]
        
        # Probabilités de base par pilote (basées sur performances 2024)
        self.base_probabilities = {
            1: 0.45,    # Verstappen
            16: 0.18,   # Leclerc
            44: 0.15,   # Hamilton
            4: 0.12,    # Norris
            55: 0.10,   # Sainz
            63: 0.08,   # Russell
            81: 0.07,   # Piastri
            11: 0.06,   # Perez
            14: 0.05,   # Alonso
            18: 0.04,   # Stroll
            31: 0.03,   # Ocon
            10: 0.02,   # Gasly
        }
        
        # Mapping constructeurs
        self.pilot_to_constructor = {
            1: 1, 11: 1,  # Red Bull
            44: 3, 63: 3,  # Mercedes  
            16: 2, 55: 2,  # Ferrari
            4: 4, 81: 4,   # McLaren
            14: 6, 18: 6,  # Aston Martin
            31: 5, 10: 5,  # Alpine
            77: 8, 24: 8,  # Kick Sauber
            20: 9, 27: 9,  # Haas
            23: 10, 2: 10, # Williams
            22: 7, 3: 7    # RB
        }
    
    def calculate_probabilities(self, grid_order, circuit, weather):
        """
        Calcule les probabilités basées sur la grille, circuit et météo
        """
        predictions = []
        
        # Facteurs météo
        weather_factors = {
            "☀️ Normal": {"experienced_bonus": 0, "grid_penalty": 0.8},
            "🌧️ Pluie": {"experienced_bonus": 0.1, "grid_penalty": 0.6},
            "🌡️ Chaud": {"experienced_bonus": 0.05, "grid_penalty": 0.75},
            "💨 Venteux": {"experienced_bonus": 0.03, "grid_penalty": 0.85}
        }
        
        # Pilotes expérimentés (bonus sous pluie/conditions difficiles)
        experienced_pilots = [44, 14, 77]  # Hamilton, Alonso, Bottas
        
        weather_factor = weather_factors.get(weather, weather_factors["☀️ Normal"])
        
        for i, pilot_id in enumerate(grid_order):
            grid_position = i + 1
            base_prob = self.base_probabilities.get(pilot_id, 0.01)
            
            # Facteur position grille
            grid_factor = max(0.1, 1 - (grid_position - 1) * weather_factor["grid_penalty"] * 0.1)
            
            # Bonus expérience en conditions difficiles
            experience_bonus = weather_factor["experienced_bonus"] if pilot_id in experienced_pilots else 0
            
            # Facteur aléatoire pour la variabilité
            random_factor = 0.9 + random.random() * 0.2
            
            # Calcul probabilité finale
            final_prob = base_prob * grid_factor * random_factor + experience_bonus
            
            predictions.append({
                'pilot_id': pilot_id,
                'pilot_name': self.pilot_names.get(pilot_id, f"Pilote {pilot_id}"),
                'constructor_name': self.constructor_names.get(self.pilot_to_constructor.get(pilot_id, 1), "Inconnu"),
                'grid_position': grid_position,
                'probability': min(final_prob, 0.8),  # Cap à 80%
                'percentage': round(min(final_prob, 0.8) * 100, 1)
            })
        
        # Normalisation des probabilités
        total_prob = sum(p['probability'] for p in predictions)
        for pred in predictions:
            pred['probability'] = pred['probability'] / total_prob
            pred['percentage'] = round(pred['probability'] * 100, 1)
        
        # Tri par probabilité décroissante
        predictions.sort(key=lambda x: x['probability'], reverse=True)
        
        return predictions

def main():
    predictor = SimpleF1Predictor()
    
    # En-tête principal
    st.markdown('<h1 class="main-header">🏁 F1 RACE PREDICTOR 🏎️</h1>', unsafe_allow_html=True)
    st.markdown("### Prédisez le prochain gagnant de Formule 1 !")
    
    # Note temporaire
    st.info("🔧 **Version Simplifiée** - En attente de la résolution du problème pandas/numpy")
    
    # Configuration de la course
    st.header("🏁 Configuration de la Course")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Sélection du circuit
        circuit = st.selectbox(
            "🏎️ Circuit",
            options=predictor.circuits,
            index=1  # Silverstone par défaut
        )
        
        # Conditions météo
        weather = st.selectbox(
            "🌦️ Conditions Météo",
            options=["☀️ Normal", "🌧️ Pluie", "🌡️ Chaud", "💨 Venteux"],
            index=0
        )
    
    with col2:
        st.subheader("📋 Ordre de la Grille")
        
        # Grille par défaut basée sur championnat 2024
        default_grid = [1, 16, 44, 4, 55, 63, 81, 11, 14, 18]
        
        # Interface pour réorganiser la grille
        st.write("**Top 10 de la grille:**")
        
        # Sélecteurs pour chaque position
        grid_order = []
        available_pilots = list(predictor.pilot_names.keys())
        
        for i in range(10):
            default_pilot = default_grid[i] if i < len(default_grid) else available_pilots[0]
            pilot = st.selectbox(
                f"P{i+1}:",
                options=available_pilots,
                format_func=lambda x: predictor.pilot_names[x],
                key=f"grid_{i}",
                index=available_pilots.index(default_pilot) if default_pilot in available_pilots else 0
            )
            grid_order.append(pilot)
    
    # Bouton de prédiction
    if st.button("🚀 Prédire le Gagnant!", type="primary", use_container_width=True):
        with st.spinner("🔮 Calcul des probabilités..."):
            # Calcul des prédictions
            predictions = predictor.calculate_probabilities(grid_order, circuit, weather)
            
            # Résultats
            st.success("✅ Prédiction terminée!")
            
            # Gagnant prédit
            winner = predictions[0]
            st.markdown(f"""
            <div class="prediction-winner">
                🏆 GAGNANT PRÉDIT: {winner['pilot_name']} ({winner['constructor_name']}) 
                <br>📊 Probabilité: {winner['percentage']:.1f}% | 🏁 Position Grille: P{winner['grid_position']}
            </div>
            """, unsafe_allow_html=True)
            
            # Métriques clés
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("🥇 Favori", winner['pilot_name'], f"{winner['percentage']:.1f}%")
            
            with col2:
                second = predictions[1]
                st.metric("🥈 Second", second['pilot_name'], f"{second['percentage']:.1f}%")
            
            with col3:
                gap = winner['percentage'] - second['percentage']
                st.metric("📊 Écart", f"{gap:.1f}%")
            
            with col4:
                competitiveness = "Élevée" if gap < 10 else "Moyenne" if gap < 20 else "Faible"
                st.metric("⚡ Compétitivité", competitiveness)
            
            # Classement détaillé
            st.header("🏆 Classement Complet")
            
            for i, pred in enumerate(predictions):
                emoji = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else "🏎️"
                
                st.markdown(f"""
                <div class="pilot-card">
                    {emoji} <strong>{i+1}. {pred['pilot_name']}</strong> ({pred['constructor_name']})
                    <br>📊 {pred['percentage']:.1f}% | 🏁 Grille P{pred['grid_position']}
                </div>
                """, unsafe_allow_html=True)
            
            # Analyse contextuelle
            st.header("🔍 Analyse Contextuelle")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🌦️ Impact Météo")
                if weather == "🌧️ Pluie":
                    st.info("💧 La pluie favorise les pilotes expérimentés (Hamilton, Alonso)")
                elif weather == "🌡️ Chaud":
                    st.info("🌡️ La chaleur met l'accent sur la gestion des pneus")
                elif weather == "💨 Venteux":
                    st.info("💨 Le vent peut avantager certaines aérodynamiques")
                else:
                    st.info("☀️ Conditions normales - course standard")
            
            with col2:
                st.subheader("🏎️ Circuit")
                circuit_tips = {
                    "Monaco": "Pole position cruciale - dépassements très difficiles",
                    "Silverstone": "Circuit rapide - avantage historique Mercedes",
                    "Spa-Francorchamps": "Météo changeante possible - DRS important",
                    "Monza": "Temple de la vitesse - faible appui aéro"
                }
                st.info(circuit_tips.get(circuit, "Circuit technique"))
            
            # Conseils
            st.subheader("💡 Conseils Stratégiques")
            
            if winner['percentage'] > 35:
                st.success(f"🎯 {winner['pilot_name']} est le grand favori")
            elif winner['percentage'] < 25:
                st.warning("⚡ Course très ouverte - plusieurs gagnants possibles")
            
            if winner['grid_position'] > 3:
                st.info("🚀 Remontée possible depuis le milieu de grille")

if __name__ == "__main__":
    main()