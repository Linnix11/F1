import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Chargement des données
drivers = pd.read_csv("drivers.csv")
races = pd.read_csv("races.csv")
results = pd.read_csv("results.csv")
constructors = pd.read_csv("constructors.csv")
weather = pd.read_csv("F1 Weather(2023-2018).csv")

# Nettoyage results
results['position'] = pd.to_numeric(results['position'].replace(['\\N', 'N', ''], np.nan), errors='coerce')
results['points'] = pd.to_numeric(results['points'], errors='coerce').fillna(0)
results['grid'] = pd.to_numeric(results['grid'], errors='coerce')
results = results.dropna(subset=['position']).query('position > 0')

# Préparation météo
weather.rename(columns={'Round Number': 'round'}, inplace=True)
weather['Rainfall'] = weather['Rainfall'].astype(int)
weather_avg = weather.groupby(['Year', 'round']).agg({
    'AirTemp': 'mean', 'TrackTemp': 'mean', 'Humidity': 'mean',
    'Rainfall': 'mean', 'WindSpeed': 'mean'
}).reset_index().rename(columns={'Year': 'year'})

# Fusion des données
df = results.merge(drivers[['driverId', 'surname']], on='driverId')
df = df.merge(constructors[['constructorId', 'name']], on='constructorId')
df = df.merge(races[['raceId', 'year', 'circuitId', 'round']], on='raceId')
df = df.merge(weather_avg, on=['year', 'round'], how='left')

# Tri chronologique
df = df.sort_values(['driverId', 'year', 'round'])

# Création des features
df['winner'] = (df['position'] == 1).astype(int)
df['total_prev_wins'] = df.groupby('driverId')['winner'].cumsum().shift(1).fillna(0)
df['circuit_prev_wins'] = df.groupby(['driverId', 'circuitId'])['winner'].apply(
    lambda x: x.shift(1).cumsum()
).reset_index(level=[0,1], drop=True).fillna(0)

df['avg_last5_points'] = df.groupby('driverId')['points'].transform(
    lambda x: x.shift(1).rolling(5, min_periods=1).mean().fillna(0)
)
df['avg_last3_position'] = df.groupby('driverId')['position'].transform(
    lambda x: x.shift(1).rolling(3, min_periods=1).mean().fillna(15)
)
df['season_points'] = df.groupby(['driverId', 'year'])['points'].cumsum().shift(1).fillna(0)
df['constructor_season_wins'] = df.groupby(['constructorId', 'year'])['winner'].cumsum().shift(1).fillna(0)

# Remplissage météo
weather_defaults = {'AirTemp': 25, 'TrackTemp': 35, 'Humidity': 60, 'Rainfall': 0, 'WindSpeed': 5}
for col, default in weather_defaults.items():
    df[col] = df[col].fillna(default)

# Encodage
le_driver = LabelEncoder()
le_constructor = LabelEncoder()
le_circuit = LabelEncoder()

df['driver_encoded'] = le_driver.fit_transform(df['driverId'].astype(str))
df['constructor_encoded'] = le_constructor.fit_transform(df['constructorId'].astype(str))
df['circuit_encoded'] = le_circuit.fit_transform(df['circuitId'].astype(str))

# Sélection features
features = [
    'grid', 'total_prev_wins', 'circuit_prev_wins', 'avg_last5_points',
    'avg_last3_position', 'season_points', 'constructor_season_wins',
    'AirTemp', 'TrackTemp', 'Humidity', 'Rainfall', 'WindSpeed',
    'constructor_encoded', 'circuit_encoded', 'driver_encoded'
]

target = 'winner'

# Dataset final
df_ml = df[df['year'].between(2018, 2023)][features + [target]].dropna()

print(f"Dataset ML final: {len(df_ml)} lignes, {len(features)} features")
print(f"Victoires: {df_ml[target].sum()} ({df_ml[target].mean():.1%})")
print("Verification prev_wins:")
print(df_ml[['total_prev_wins', 'circuit_prev_wins']].describe())

# Export
df_ml.to_csv("ML_Data.csv", index=False)
print("Dataset exporté: F1_ML_Dataset.csv")