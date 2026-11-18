"""
FraudGuard — Module d'Entraînement de la Baseline (Logistic Regression).

Rôle :
  1. Charger les jeux prétraités Train et Validation (data/processed/*_preprocessed.csv).
  2. Séparer les features X de la cible y (Class).
     - Exclut 'Time' (métadonnée temporelle conservée hors modèle) et 'Class' (cible).
  3. Valider rigoureusement la cohérence des données :
     - Présence de 'Class'.
     - Absence de valeurs NaN et infinies (+inf / -inf).
     - Identité stricte du nombre et de l'ordre des features (Train vs Validation).
     - Présence obligatoire des deux classes (0 et 1) dans la cible.
  4. Entraîner une Régression Logistique avec class_weight='balanced'
     exclusivement sur le jeu d'entraînement.
  5. Vérifier la convergence mathématique de l'optimiseur.
  6. Sauvegarder le modèle entraîné dans models/logistic_regression.joblib.
"""

from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Charge le fichier de configuration YAML du projet."""
    path = Path(config_path)
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / config_path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def separate_features_and_target(
    df: pd.DataFrame, target_col: str = "Class"
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Sépare les variables explicatives X de la variable cible y.
    Exclut explicitement :
      - 'Time' : métadonnée temporelle brute préservée dans le fichier mais non utilisée.
      - target_col ('Class') : variable cible binaire à prédire.

    Retourne :
      (X, y) avec les colonnes ordonnées (V1..V28, Amount, time_sin, time_cos).
    """
    excluded = {"Time", target_col}
    feature_cols = [c for c in df.columns if c not in excluded]

    # Ordre strict et déterministe : V1 à V28, puis Amount, time_sin, time_cos
    pca_cols = sorted(
        [c for c in feature_cols if c.startswith("V") and c[1:].isdigit()],
        key=lambda c: int(c[1:]),
    )
    engineered_cols = [c for c in feature_cols if c not in pca_cols]
    ordered_cols = pca_cols + sorted(engineered_cols)

    return df[ordered_cols].copy(), df[target_col].copy()


def validate_training_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    target_col: str = "Class",
) -> None:
    """
    Valide l'intégrité et la cohérence stricte des données avant entraînement :
      1. Présence de la cible avec exactement deux classes (0 et 1) dans Train et Val.
      2. Absence totale de NaN dans X et y.
      3. Absence totale de valeurs infinies (inf / -inf) dans X.
      4. Identité stricte du nombre et de l'ordre des colonnes entre Train et Val.
    """
    # 1. Vérification des classes dans la cible
    for name, y in [("Train", y_train), ("Validation", y_val)]:
        unique_classes = set(y.unique())
        if unique_classes != {0, 1}:
            raise ValueError(
                f"ERREUR : la variable cible dans '{name}' doit contenir exactement les classes {{0, 1}}. "
                f"Classes détectées : {unique_classes}."
            )

    # 2. Vérification des valeurs manquantes (NaN)
    for name, X, y in [("Train", X_train, y_train), ("Validation", X_val, y_val)]:
        n_nan_X = int(X.isnull().sum().sum())
        n_nan_y = int(y.isnull().sum())
        if n_nan_X > 0 or n_nan_y > 0:
            raise ValueError(
                f"ERREUR : valeurs manquantes (NaN) détectées dans '{name}' "
                f"(X: {n_nan_X}, y: {n_nan_y}). Le pipeline est arrêté."
            )

    # 3. Vérification des valeurs infinies (inf / -inf)
    for name, X in [("Train", X_train), ("Validation", X_val)]:
        numeric_cols = X.select_dtypes(include=[np.number])
        n_inf = int(np.isinf(numeric_cols).sum().sum())
        if n_inf > 0:
            raise ValueError(
                f"ERREUR : {n_inf} valeur(s) infinie(s) détectée(s) dans X_{name}. "
                "Le pipeline est arrêté."
            )

    # 4. Cohérence et ordre des features entre Train et Validation
    train_features = list(X_train.columns)
    val_features = list(X_val.columns)
    if train_features != val_features:
        diff_cols = set(train_features) ^ set(val_features)
        raise ValueError(
            f"ERREUR : divergence de features entre Train et Validation. "
            f"Différences détectées : {diff_cols}."
        )


def build_logistic_regression(config: dict) -> LogisticRegression:
    """
    Instancie le modèle LogisticRegression configuré pour données déséquilibrées.
    Hyperparamètres chargés depuis config.yaml :
      - class_weight='balanced'
      - max_iter (ex: 1000)
      - C (ex: 0.1)
      - solver (ex: 'lbfgs')
      - random_state (ex: 42)
    """
    cfg = config["models"]["logistic_regression"]
    random_state = int(config["project"]["random_state"])

    max_iter = int(cfg.get("max_iter", 1000))
    class_weight = cfg.get("class_weight", "balanced")
    c_param = float(cfg.get("C", 0.1))
    solver = cfg.get("solver", "lbfgs")

    model = LogisticRegression(
        max_iter=max_iter,
        class_weight=class_weight,
        C=c_param,
        solver=solver,
        random_state=random_state,
    )
    return model


def train_baseline_model(config_path: str = "configs/config.yaml") -> LogisticRegression:
    """
    Pipeline principal d'entraînement de la Baseline Logistic Regression :
      1. Charge les jeux prétraités Train et Validation.
      2. Sépare X et y (exclut 'Time' et 'Class').
      3. Valide strictement la cohérence des données.
      4. Entraîne le modèle LogisticRegression sur le Train uniquement.
      5. Vérifie la convergence.
      6. Sauvegarde le modèle dans models/logistic_regression.joblib.
    """
    config = load_config(config_path)

    train_path = Path(config["data"]["train_preprocessed_path"])
    val_path = Path(config["data"]["val_preprocessed_path"])
    output_dir = Path(config["models"]["output_dir"])
    target_col = config["data"]["target_column"]
    model_save_path = output_dir / "logistic_regression.joblib"

    print("=" * 75)
    print("FRAUDGUARD — ENTRAÎNEMENT BASELINE : LOGISTIC REGRESSION")
    print("=" * 75)

    # ── 1. Chargement des données prétraitées ─────────────────────────
    print("\n[1/5] Chargement des données prétraitées :")
    for path, label in [(train_path, "Train"), (val_path, "Validation")]:
        if not path.exists():
            raise FileNotFoundError(
                f"Fichier introuvable : {path.resolve()}. "
                "Veuillez exécuter src/features/build_features.py d'abord."
            )
        print(f"      ✓ {label:11s} : {path}")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)

    # ── 2. Séparation de X et y ───────────────────────────────────────
    print("\n[2/5] Séparation des variables explicatives (X) et de la cible (y) :")
    X_train, y_train = separate_features_and_target(df_train, target_col)
    X_val, y_val = separate_features_and_target(df_val, target_col)

    feature_names = list(X_train.columns)
    print(f"      ✓ Nombre de features : {len(feature_names)}")
    print(f"      ✓ Colonne 'Time'     : Exclue des features modèles (conservée hors modèle)")
    print(f"      ✓ Colonne '{target_col}'    : Définie comme variable cible binaire")
    print(f"      ✓ Features modèles   : {feature_names[:6]} ... {feature_names[-4:]}")

    # ── 3. Contrôles de cohérence des données ────────────────────────
    print("\n[3/5] Vérification de la cohérence des données :")
    validate_training_data(X_train, y_train, X_val, y_val, target_col)

    train_n = len(X_train)
    val_n = len(X_val)
    train_fraud = int(y_train.sum())
    val_fraud = int(y_val.sum())
    train_legit = train_n - train_fraud
    val_legit = val_n - val_fraud

    print(f"      ✓ Présence de la colonne '{target_col}' et des 2 classes {{0, 1}} : Validée")
    print(f"      ✓ Absence de NaN et de valeurs infinies (+inf/-inf)         : Validée (0 anomalie)")
    print(f"      ✓ Même nombre ({len(feature_names)}) et même ordre de features (Train vs Val) : Validé")
    print(f"\n      Répartition des classes :")
    print(f"        • Train      : {train_n:>7,} lignes | Légitimes : {train_legit:>6,} ({train_legit/train_n*100:.3f} %) | Fraudes : {train_fraud:>3} ({train_fraud/train_n*100:.3f} %)")
    print(f"        • Validation : {val_n:>7,} lignes | Légitimes : {val_legit:>6,} ({val_legit/val_n*100:.3f} %) | Fraudes : {val_fraud:>3} ({val_fraud/val_n*100:.3f} %)")

    # ── 4. Instanciation et entraînement sur Train uniquement ────────
    print("\n[4/5] Configuration et entraînement de la Logistic Regression...")
    model = build_logistic_regression(config)

    print(f"      Paramètres appliqués :")
    print(f"        - class_weight : {model.class_weight} (compense le déséquilibre de 1:599)")
    print(f"        - max_iter     : {model.max_iter}")
    print(f"        - C            : {model.C} (régularisation L2)")
    print(f"        - solver       : {model.solver}")
    print(f"        - random_state : {model.random_state}")

    start_time = time.time()
    model.fit(X_train, y_train)
    elapsed_time = time.time() - start_time

    # Vérification explicite de la convergence
    n_iterations = int(model.n_iter_[0])
    has_converged = n_iterations < model.max_iter
    print(f"\n      Résultats de l'entraînement :")
    print(f"        • Durée d'entraînement     : {elapsed_time:.2f} secondes")
    print(f"        • Itérations effectuées    : {n_iterations} / {model.max_iter}")
    print(f"        • Statut de convergence    : {'CONVERGÉ avec succès ✓' if has_converged else 'NON CONVERGÉ ✗'}")

    if not has_converged:
        raise RuntimeError(
            f"Attention : le modèle n'a pas convergé après {model.max_iter} itérations. "
            "Augmentez 'max_iter' dans configs/config.yaml."
        )

    # ── 5. Sauvegarde du modèle ──────────────────────────────────────
    print(f"\n[5/5] Sauvegarde du modèle entraîné :")
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_save_path)
    file_size_kb = model_save_path.stat().st_size / 1024

    print(f"      ✓ Modèle sauvegardé avec succès dans : {model_save_path.resolve()}")
    print(f"      ✓ Taille du fichier                  : {file_size_kb:.2f} Ko")
    print("=" * 75)

    return model


if __name__ == "__main__":
    train_baseline_model()
