import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split


def charger_donnees(chemin: str = "ML_Data.csv", cible: str = "vainqueur"):
    df = pd.read_csv(chemin)
    if cible not in df.columns:
        raise ValueError(f"Colonne cible '{cible}' absente de {chemin}")
    X = df.drop(columns=[cible])
    y = df[cible].astype(int)
    return X, y, list(X.columns)


def entrainer_rf_simple(X: pd.DataFrame, y: pd.Series):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    modele = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    modele.fit(X_train, y_train)
    y_pred = modele.predict(X_test)
    precision = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    try:
        y_proba = modele.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_proba)
    except Exception:
        auc = np.nan
    note = float(np.clip(auc if not np.isnan(auc) else f1, 0.0, 1.0))
    return modele, note


def assurer_colonnes(df: pd.DataFrame, colonnes: list[str]) -> pd.DataFrame:
    for c in colonnes:
        if c not in df.columns:
            df[c] = 0
    return df[colonnes]


def evaluer_candidats(modele, meta, chemin_candidats: str, chemin_export: str, top: int, seuil: float):
    candidats = pd.read_csv(chemin_candidats)
    colonnes_features = meta.get("feature_cols", [])
    X_candidats = assurer_colonnes(candidats.copy(), colonnes_features)
    try:
        probas = modele.predict_proba(X_candidats)[:, 1]
    except Exception:
        try:
            scores = modele.decision_function(X_candidats)
            probas = (scores - scores.min()) / (scores.max() - scores.min() + 1e-12)
        except Exception:
            probas = np.zeros(len(X_candidats))
    
    resultat = candidats.copy()
    resultat["proba_vainqueur"] = probas
    resultat["vainqueur_pred"] = (resultat["proba_vainqueur"] >= float(seuil)).astype(int)
    resultat = resultat.sort_values("proba_vainqueur", ascending=False)
    
    if chemin_export:
        resultat.to_csv(chemin_export, index=False)
    
    colonnes_nom = [c for c in ["driver_name", "surname", "driver", "pilote", "name"] if c in resultat.columns]
    ligne_top = resultat.iloc[0]
    nom_top = str(ligne_top[colonnes_nom[0]]) if colonnes_nom else (
        f"pilote_encode={int(ligne_top['pilote_encode'])}" if 'pilote_encode' in ligne_top.index else "<inconnu>"
    )
    print(f"{nom_top} {float(ligne_top['proba_vainqueur']):.3f}")
    
    colonnes_affichage = colonnes_nom + [c for c in ["pilote_encode", "circuit_encode", "grid", "AirTemp", "proba_vainqueur"] if c in resultat.columns]
    print(resultat[colonnes_affichage].head(top).to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="ML_Data.csv")
    parser.add_argument("--target", type=str, default="vainqueur")
    parser.add_argument("--candidats", type=str, default=None)
    parser.add_argument("--export", type=str, default="candidats_scored.csv")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--threshold", type=str, default="0.5")
    args, _ = parser.parse_known_args()

    X, y, colonnes_features = charger_donnees(args.data, args.target)
    modele, note = entrainer_rf_simple(X, y)
    joblib.dump(modele, "modele_random_forest_f1.pkl")
    joblib.dump({"feature_cols": colonnes_features}, "modele_random_forest_f1_meta.pkl")

    print(f"{note:.3f}")

    if args.candidats:
        meta = joblib.load("modele_random_forest_f1_meta.pkl")
        evaluer_candidats(modele, meta, args.candidats, args.export, args.top, float(args.threshold))


if __name__ == "__main__":
    main()
