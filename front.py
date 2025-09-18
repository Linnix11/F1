import os
import pandas as pd
import numpy as np
import streamlit as st
import joblib


TITLE = "F1 - Prédiction du vainqueur (Streamlit)"
DATA_CANDIDATS = "candidats.csv"
MODEL_PATH = "modele_random_forest_f1.pkl"
META_PATH = "modele_random_forest_f1_meta.pkl"


@st.cache_data
def load_candidates(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
        except Exception:
            df = pd.DataFrame()
    else:
        df = pd.DataFrame()
    return df


@st.cache_resource
def load_model_and_meta(model_path: str, meta_path: str):
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        return None, None
    try:
        model = joblib.load(model_path)
        meta = joblib.load(meta_path)
        return model, meta
    except Exception:
        return None, None


def ensure_columns(df: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame:
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0
    return df[required_cols]


def main():
    st.set_page_config(page_title=TITLE, page_icon="🏁", layout="wide")
    st.title(TITLE)

    st.markdown("Ajoutez/éditez les candidats (une ligne = un pilote). Puis sauvegardez et scortez pour obtenir les probabilités.")

    # Charger modèle/méta (facultatif pour édition, requis pour scoring)
    model, meta = load_model_and_meta(MODEL_PATH, META_PATH)
    if model is None or meta is None:
        st.warning("Aucun modèle trouvé. Entraînez d'abord le modèle avec ml.py pour activer le scoring.")

    # Colonnes minimales utiles (vous pouvez en ajouter davantage selon vos features)
    base_cols = [
        "driver_name", "pilote_encode", "circuit_encode", "grid",
        "AirTemp", "TrackTemp", "Humidity", "Rainfall", "WindSpeed"
    ]

    # Charger candidats existants
    df_cand = load_candidates(DATA_CANDIDATS)
    if df_cand.empty:
        df_cand = pd.DataFrame(columns=base_cols)

    # Formulaire latéral pour ajouter un candidat
    with st.sidebar:
        st.header("Ajouter un candidat")
        name = st.text_input("Nom du pilote", value="")
        pilote_encode = st.number_input("pilote_encode", value=0, min_value=0, step=1)
        circuit_encode = st.number_input("circuit_encode", value=0, min_value=0, step=1)
        AirTemp = st.number_input("AirTemp (°C)", value=25.0)
        TrackTemp = st.number_input("TrackTemp (°C)", value=35.0)
        Humidity = st.number_input("Humidité (%)", value=60.0)
        Rainfall = st.number_input("Pluie (mm)", value=0.0)
        WindSpeed = st.number_input("Vent (m/s)", value=3.0)
        if st.button("Ajouter à la liste"):
            new_row = {
                "driver_name": name,
                "pilote_encode": int(pilote_encode),
                "circuit_encode": int(circuit_encode),
                "AirTemp": float(AirTemp),
                "TrackTemp": float(TrackTemp),
                "Humidity": float(Humidity),
                "Rainfall": float(Rainfall),
                "WindSpeed": float(WindSpeed),
            }
            df_cand = pd.concat([df_cand, pd.DataFrame([new_row])], ignore_index=True)
            st.success("Candidat ajouté. Pensez à sauvegarder.")

    st.subheader("Candidats (éditable)")
    # S'assurer des colonnes de base
    for col in base_cols:
        if col not in df_cand.columns:
            df_cand[col] = [] if col == "driver_name" else 0
    edited_df = st.data_editor(
        df_cand[base_cols],
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "grid": st.column_config.NumberColumn("grid (position de départ)", min_value=1, step=1),
        },
    )

    # Outils de gestion de la grille de départ
    gcol1, gcol2, gcol3 = st.columns(3)
    with gcol1:
        if st.button("Assigner grid 1..N (ordre du tableau)"):
            edited_df = edited_df.copy()
            edited_df["grid"] = list(range(1, len(edited_df) + 1))
            st.success("Grid assignée séquentiellement.")
    with gcol2:
        if st.button("Trier par grid croissant"):
            edited_df = edited_df.sort_values("grid", ascending=True).reset_index(drop=True)
    with gcol3:
        # Vérification unicité grid
        if "grid" in edited_df.columns:
            dups = edited_df["grid"].duplicated(keep=False)
            missing = edited_df["grid"].isna().sum()
            if dups.any():
                st.warning("Des positions de grille en double existent. Corrigez avant scoring.")
            if missing:
                st.warning(f"{int(missing)} position(s) de grille manquante(s).")

    # Paramètres météo globaux (édition en masse)
    st.subheader("Paramètres météo globaux (appliquer à toutes les lignes)")
    mcol1, mcol2, mcol3, mcol4, mcol5 = st.columns(5)
    with mcol1:
        glob_air = st.number_input("AirTemp (°C)", value=float(edited_df["AirTemp"].mean() if len(edited_df) else 25.0))
    with mcol2:
        glob_track = st.number_input("TrackTemp (°C)", value=float(edited_df["TrackTemp"].mean() if len(edited_df) else 35.0))
    with mcol3:
        glob_hum = st.number_input("Humidité (%)", value=float(edited_df["Humidity"].mean() if len(edited_df) else 60.0))
    with mcol4:
        glob_rain = st.number_input("Pluie (mm)", value=float(edited_df["Rainfall"].mean() if len(edited_df) else 0.0))
    with mcol5:
        glob_wind = st.number_input("Vent (m/s)", value=float(edited_df["WindSpeed"].mean() if len(edited_df) else 3.0))

    if st.button("Appliquer la météo à toutes les lignes"):
        edited_df = edited_df.copy()
        for col, val in [("AirTemp", glob_air), ("TrackTemp", glob_track), ("Humidity", glob_hum), ("Rainfall", glob_rain), ("WindSpeed", glob_wind)]:
            if col in edited_df.columns:
                edited_df[col] = val
        st.success("Météo appliquée à toutes les lignes. Pensez à sauvegarder.")

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Sauvegarder candidats.csv"):
            edited_df.to_csv(DATA_CANDIDATS, index=False)
            st.success(f"Sauvegardé: {DATA_CANDIDATS}")
    with col2:
        if st.button("Vider la liste"):
            edited_df = pd.DataFrame(columns=base_cols)
            edited_df.to_csv(DATA_CANDIDATS, index=False)
            st.success("Liste vidée.")
    with col3:
        st.write("")

    st.markdown("---")
    st.subheader("Scoring des candidats")
    if model is None or meta is None:
        st.info("Scoring indisponible tant que le modèle n'est pas entraîné et disponible.")
        return

    feature_cols = meta.get("feature_cols", [])
    threshold_auto = meta.get("best_threshold")

    # Paramètres de scoring
    top_n = st.number_input("Top N à afficher", value=10, min_value=1, step=1)
    use_auto_threshold = st.checkbox("Seuil auto (F1 optimal)", value=True if threshold_auto is not None else False)
    manual_threshold = st.slider("Seuil manuel", min_value=0.0, max_value=1.0, value=float(threshold_auto or 0.5), step=0.01)

    if st.button("Scorer maintenant"):
        # Sauver la version éditée avant scoring
        edited_df.to_csv(DATA_CANDIDATS, index=False)

        # Aligner colonnes
        X_cand = ensure_columns(edited_df.copy(), feature_cols)
        # Alerte si 'grid' manquante côté modèle
        if "grid" in edited_df.columns and "grid" not in feature_cols:
            st.info("Le modèle actuel n'utilise pas 'grid'. Réentraînez le modèle pour l'intégrer si nécessaire.")

        # Probas
        if hasattr(model, "predict_proba"):
            probas = model.predict_proba(X_cand)[:, 1]
        else:
            try:
                scores = model.decision_function(X_cand)
                probas = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
            except Exception:
                probas = np.zeros(len(X_cand))

        out = edited_df.copy()
        out["proba_vainqueur"] = probas

        # Seuil
        used_threshold = float(threshold_auto) if use_auto_threshold and threshold_auto is not None else float(manual_threshold)
        out["vainqueur_pred"] = (out["proba_vainqueur"] >= used_threshold).astype(int)
        out = out.sort_values("proba_vainqueur", ascending=False)

        st.write(f"Seuil utilisé: {used_threshold:.3f}")
        st.dataframe(out.head(top_n), use_container_width=True)

        # Export
        export_name = "candidats_scored.csv"
        out.to_csv(export_name, index=False)
        st.success(f"Scores exportés: {export_name}")

        if not out.empty:
            top1 = out.iloc[0]
            st.markdown(f"### 🏆 Gagnant prédit: {top1.get('driver_name', 'inconnu')} — proba={top1['proba_vainqueur']:.2%}")


if __name__ == "__main__":
    main()


