import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="🏎️ F1 Prediction Dashboard",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS pour améliorer l'apparence
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #FF1E1E;
        text-align: center;
        font-weight: bold;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #FF1E1E;
    }
    .prediction-box {
        background: linear-gradient(90deg, #FF1E1E 0%, #FF6B6B 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Fonction de chargement des données avec cache
@st.cache_data
def load_data():
    """Charge toutes les données F1"""
    try:
        circuits = pd.read_csv("circuits.csv")
        constructors = pd.read_csv("constructors.csv")
        drivers = pd.read_csv("drivers.csv")
        races = pd.read_csv("races.csv")
        results = pd.read_csv("results.csv")
        qualifying = pd.read_csv("qualifying.csv")
        constructor_standings = pd.read_csv("constructor_standings.csv")
        driver_standings = pd.read_csv("driver_standings.csv")
        
        return {
            'circuits': circuits,
            'constructors': constructors, 
            'drivers': drivers,
            'races': races,
            'results': results,
            'qualifying': qualifying,
            'constructor_standings': constructor_standings,
            'driver_standings': driver_standings
        }
    except FileNotFoundError as e:
        st.error(f"Erreur: {e}. Assurez-vous que les fichiers CSV sont dans le bon répertoire.")
        return None

# Chargement des données
data = load_data()
if data is None:
    st.stop()

# Titre principal
st.markdown('<h1 class="main-header">🏎️ Formula 1 Prediction Dashboard</h1>', unsafe_allow_html=True)

# Sidebar pour la navigation
st.sidebar.title("🏁 Navigation")
page = st.sidebar.selectbox("Choisir une page:", 
                           ["📊 Overview", "📈 Analyses", "🔮 Prédictions", "🏆 Comparaisons"])

if page == "📊 Overview":
    st.header("📊 Vue d'ensemble des données F1")
    
    # Métriques générales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_races = len(data['races'])
        st.metric("Total Courses", total_races, delta="Depuis 1950")
    
    with col2:
        total_drivers = len(data['drivers'])
        st.metric("Pilotes", total_drivers, delta="Uniques")
    
    with col3:
        total_constructors = len(data['constructors'])
        st.metric("Constructeurs", total_constructors, delta="Différents")
    
    with col4:
        years_span = data['races']['year'].max() - data['races']['year'].min()
        st.metric("Années de données", years_span + 1, delta=f"1950-{data['races']['year'].max()}")

    # Évolution du nombre de courses par saison
    st.subheader("🏁 Évolution du nombre de courses par saison")
    
    courses_par_saison = data['races'].groupby("year")["raceId"].count().reset_index()
    courses_par_saison.columns = ['Année', 'Nombre de courses']
    
    fig = px.line(courses_par_saison, x='Année', y='Nombre de courses',
                  title="Nombre de courses par saison",
                  markers=True)
    fig.update_layout(height=400, showlegend=False)
    fig.update_traces(line_color='#FF1E1E', line_width=3)
    st.plotly_chart(fig, use_container_width=True)

elif page == "📈 Analyses":
    st.header("📈 Analyses détaillées")
    
    # Sélecteur d'analyse
    analysis_type = st.selectbox("Type d'analyse:", 
                                ["Victoires par pilote", "Performance des constructeurs", 
                                 "Circuits les plus fréquents", "Position départ vs arrivée"])
    
    if analysis_type == "Victoires par pilote":
        st.subheader("🏆 Victoires par pilote depuis 2000")
        
        # Filtres
        col1, col2 = st.columns(2)
        with col1:
            year_range = st.slider("Période:", 2000, 2024, (2000, 2024))
        with col2:
            min_wins = st.slider("Minimum de victoires:", 1, 20, 5)
        
        # Calcul des victoires
        winners = data['results'][data['results']["positionOrder"] == 1]
        winners = winners.merge(data['races'][["raceId","year"]], on="raceId")
        winners = winners.merge(data['drivers'][["driverId","surname","forename"]], on="driverId")
        
        victoires = winners[(winners['year'] >= year_range[0]) & 
                           (winners['year'] <= year_range[1])]
        victoires = victoires.groupby(["year","surname"]).size().reset_index(name="wins")
        victoires = victoires[victoires['wins'] >= min_wins]
        
        if not victoires.empty:
            fig = px.bar(victoires, x="year", y="wins", color="surname",
                        title=f"Victoires par pilote ({year_range[0]}-{year_range[1]})")
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Aucune donnée disponible pour ces critères.")
    
    elif analysis_type == "Performance des constructeurs":
        st.subheader("🏗️ Top constructeurs par victoires")
        
        winners_team = data['results'][data['results']["positionOrder"]==1].merge(
            data['constructors'][["constructorId","name"]], on="constructorId")
        
        wins_by_team = winners_team.groupby("name").size().reset_index(name="wins").sort_values("wins",ascending=False).head(15)
        
        fig = px.bar(wins_by_team, x="wins", y="name", orientation='h',
                    title="Top 15 des constructeurs par nombre de victoires",
                    color="wins", color_continuous_scale="Reds")
        fig.update_layout(height=600, yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    
    elif analysis_type == "Circuits les plus fréquents":
        st.subheader("🏁 Circuits les plus présents en F1")
        
        circuits_count = data['races'].groupby("circuitId").size().reset_index(name="nb_races")
        circuits_count = circuits_count.merge(
            data['circuits'][["circuitId","name","location","country"]], on="circuitId")
        top_circuits = circuits_count.sort_values("nb_races", ascending=False).head(12)
        
        fig = px.bar(top_circuits, x="nb_races", y="name", orientation='h',
                    title="Top 12 des circuits les plus utilisés",
                    hover_data=["location", "country"],
                    color="nb_races", color_continuous_scale="Viridis")
        fig.update_layout(height=500, yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    
    elif analysis_type == "Position départ vs arrivée":
        st.subheader("🏁 Corrélation position de départ vs résultat final")
        
        qual_vs_result = data['results'][(data['results']["grid"] > 0) & 
                                        (data['results']["positionOrder"] > 0) & 
                                        (data['results']["grid"] <= 20) &
                                        (data['results']["positionOrder"] <= 20)]
        
        heatmap_data = qual_vs_result.groupby(["grid", "positionOrder"]).size().reset_index(name="count")
        pivot = heatmap_data.pivot(index="positionOrder", columns="grid", values="count").fillna(0)
        
        fig = px.imshow(pivot, 
                       title="Heatmap: Position de départ vs Position finale",
                       labels=dict(x="Position sur la grille", y="Position finale", color="Nombre de cas"),
                       color_continuous_scale="Reds")
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)

elif page == "🔮 Prédictions":
    st.header("🔮 Prédictions Machine Learning")
    
    st.markdown("""
    <div class="prediction-box">
        <h3>🤖 Modèle de prédiction de podium</h3>
        <p>Utilise les données historiques pour prédire les chances de podium d'un pilote</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Préparation des données pour le ML
    @st.cache_data
    def prepare_ml_data():
        # Fusionner les données nécessaires
        ml_data = data['results'].merge(data['races'][['raceId', 'year', 'circuitId']], on='raceId')
        ml_data = ml_data.merge(data['drivers'][['driverId', 'surname']], on='driverId')
        ml_data = ml_data.merge(data['constructors'][['constructorId', 'name']], on='constructorId')
        
        # Filtrer les données récentes et complètes
        ml_data = ml_data[
            (ml_data['year'] >= 2010) & 
            (ml_data['grid'] > 0) & 
            (ml_data['positionOrder'] > 0)
        ].copy()
        
        # Créer la variable cible (podium = top 3)
        ml_data['podium'] = (ml_data['positionOrder'] <= 3).astype(int)
        
        # Features d'ingénierie
        ml_data['grid_advantage'] = 21 - ml_data['grid']  # Plus c'est haut, mieux c'est
        
        # Calcul des statistiques historiques par pilote
        driver_stats = ml_data.groupby('driverId').agg({
            'podium': 'mean',
            'positionOrder': 'mean',
            'points': 'mean'
        }).rename(columns={
            'podium': 'driver_podium_rate',
            'positionOrder': 'driver_avg_position', 
            'points': 'driver_avg_points'
        }).reset_index()
        
        ml_data = ml_data.merge(driver_stats, on='driverId', how='left')
        
        # Encoder les variables catégorielles
        le_constructor = LabelEncoder()
        le_circuit = LabelEncoder()
        
        ml_data['constructor_encoded'] = le_constructor.fit_transform(ml_data['name'])
        ml_data['circuit_encoded'] = le_circuit.fit_transform(ml_data['circuitId'])
        
        return ml_data, le_constructor, le_circuit
    
    ml_data, le_constructor, le_circuit = prepare_ml_data()
    
    # Interface de prédiction
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Paramètres de prédiction")
        
        # Sélection du pilote
        available_drivers = ml_data['surname'].unique()
        selected_driver = st.selectbox("Pilote:", sorted(available_drivers))
        
        # Position sur la grille
        grid_position = st.slider("Position de départ:", 1, 20, 10)
        
        # Constructeur
        available_constructors = ml_data['name'].unique()
        selected_constructor = st.selectbox("Constructeur:", sorted(available_constructors))
        
        # Circuit (simulé)
        circuit_factor = st.slider("Facteur circuit (1=difficile, 10=favorable):", 1, 10, 5)
    
    with col2:
        st.subheader("📊 Résultats de prédiction")
        
        if st.button("🚀 Prédire le podium", type="primary"):
            # Préparer le modèle
            features = ['grid', 'grid_advantage', 'constructor_encoded', 'circuit_encoded', 
                       'driver_podium_rate', 'driver_avg_position', 'driver_avg_points']
            
            X = ml_data[features].fillna(0)
            y = ml_data['podium']
            
            # Diviser et entraîner
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            
            # Préparer les données de prédiction
            driver_data = ml_data[ml_data['surname'] == selected_driver].iloc[-1]
            
            prediction_data = np.array([[
                grid_position,
                21 - grid_position,
                le_constructor.transform([selected_constructor])[0],
                circuit_factor,  # Simulé
                driver_data['driver_podium_rate'],
                driver_data['driver_avg_position'],
                driver_data['driver_avg_points']
            ]])
            
            # Prédiction
            podium_probability = model.predict_proba(prediction_data)[0][1]
            
            # Affichage des résultats
            st.markdown(f"""
            <div class="metric-card">
                <h3>🏆 Résultat pour {selected_driver}</h3>
                <h2 style="color: #FF1E1E;">{podium_probability:.1%}</h2>
                <p>Probabilité de podium</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Graphique de probabilité
            prob_data = pd.DataFrame({
                'Résultat': ['Podium', 'Hors podium'],
                'Probabilité': [podium_probability, 1-podium_probability]
            })
            
            fig = px.pie(prob_data, values='Probabilité', names='Résultat',
                        title="Distribution des probabilités",
                        color_discrete_sequence=['#FF1E1E', '#CCCCCC'])
            st.plotly_chart(fig, use_container_width=True)
            
            # Accuracy du modèle
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            st.info(f"📈 Précision du modèle: {accuracy:.1%}")

elif page == "🏆 Comparaisons":
    st.header("🏆 Comparaisons de pilotes")
    
    col1, col2 = st.columns(2)
    
    with col1:
        available_drivers = data['drivers']['surname'].unique()
        driver1 = st.selectbox("Pilote 1:", sorted(available_drivers), index=0)
    
    with col2:
        driver2 = st.selectbox("Pilote 2:", sorted(available_drivers), index=1)
    
    if driver1 != driver2:
        # Statistiques des pilotes
        driver1_id = data['drivers'][data['drivers']['surname'] == driver1]['driverId'].iloc[0]
        driver2_id = data['drivers'][data['drivers']['surname'] == driver2]['driverId'].iloc[0]
        
        driver1_results = data['results'][data['results']['driverId'] == driver1_id]
        driver2_results = data['results'][data['results']['driverId'] == driver2_id]
        
        # Métriques de comparaison
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            wins1 = len(driver1_results[driver1_results['positionOrder'] == 1])
            wins2 = len(driver2_results[driver2_results['positionOrder'] == 1])
            st.metric(f"Victoires {driver1}", wins1)
            st.metric(f"Victoires {driver2}", wins2)
        
        with col2:
            podiums1 = len(driver1_results[driver1_results['positionOrder'] <= 3])
            podiums2 = len(driver2_results[driver2_results['positionOrder'] <= 3])
            st.metric(f"Podiums {driver1}", podiums1)
            st.metric(f"Podiums {driver2}", podiums2)
        
        with col3:
            points1 = driver1_results['points'].sum()
            points2 = driver2_results['points'].sum()
            st.metric(f"Points {driver1}", f"{points1:.0f}")
            st.metric(f"Points {driver2}", f"{points2:.0f}")
        
        with col4:
            races1 = len(driver1_results)
            races2 = len(driver2_results)
            st.metric(f"Courses {driver1}", races1)
            st.metric(f"Courses {driver2}", races2)
        
        # Graphique de comparaison
        comparison_data = pd.DataFrame({
            'Pilote': [driver1, driver2],
            'Victoires': [wins1, wins2],
            'Podiums': [podiums1, podiums2],
            'Points': [points1, points2]
        })
        
        fig = make_subplots(rows=1, cols=3, 
                           subplot_titles=('Victoires', 'Podiums', 'Points'),
                           specs=[[{"type": "bar"}, {"type": "bar"}, {"type": "bar"}]])
        
        fig.add_trace(go.Bar(x=comparison_data['Pilote'], y=comparison_data['Victoires'], 
                            name='Victoires', marker_color='#FF1E1E'), row=1, col=1)
        fig.add_trace(go.Bar(x=comparison_data['Pilote'], y=comparison_data['Podiums'], 
                            name='Podiums', marker_color='#FF6B6B'), row=1, col=2)
        fig.add_trace(go.Bar(x=comparison_data['Pilote'], y=comparison_data['Points'], 
                            name='Points', marker_color='#FF9999'), row=1, col=3)
        
        fig.update_layout(height=400, showlegend=False, title_text=f"Comparaison {driver1} vs {driver2}")
        st.plotly_chart(fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("🏎️ **Formula 1 Dashboard** | Données historiques F1 | Machine Learning & Visualisations interactives")

# Instructions d'utilisation
with st.sidebar:
    st.markdown("---")
    st.subheader("📋 Instructions")
    st.markdown("""
    **Comment utiliser ce dashboard:**
    
    1. **Overview**: Statistiques générales
    2. **Analyses**: Visualisations interactives
    3. **Prédictions**: Modèle ML de prédiction
    4. **Comparaisons**: Comparer deux pilotes
    
    **Données requises:**
    - circuits.csv
    - constructors.csv  
    - drivers.csv
    - races.csv
    - results.csv
    - qualifying.csv
    - constructor_standings.csv
    - driver_standings.csv
    """)