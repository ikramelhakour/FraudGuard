"""
FraudGuard — Module d'Ingestion et de Préparation des Données.

Rôle :
  1. Charger le dataset brut (creditcard.csv).
  2. Valider strictement les paramètres et la présence des colonnes indispensables.
  3. Vérifier l'absence de valeurs manquantes (arrêt immédiat si anomalie).
  4. Supprimer les doublons stricts avant le split (éviter le data leakage).
  5. Découper en Train (70 %) / Validation (15 %) / Test (15 %), stratifié sur Class.
  6. Sauvegarder les trois fichiers bruts découpés dans data/processed/.

Le jeu de validation sert à calibrer le seuil de décision.
Le jeu de test n'est utilisé que pour l'évaluation finale.
"""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Charge le fichier de configuration YAML du projet."""
    path = Path(config_path)
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / config_path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_ingestion_inputs(config: dict, df: pd.DataFrame) -> None:
    """
    Valide rigoureusement les paramètres de configuration et l'intégrité du dataset :
      1. target_column existe dans le dataset.
      2. test_size et val_size sont strictement compris entre 0 et 1.
      3. test_size + val_size < 1.0.
      4. Les colonnes obligatoires ('Time', 'Amount', et target) sont bien présentes.
    """
    test_size = float(config["data"]["test_size"])
    val_size = float(config["data"]["val_size"])
    target_col = config["data"]["target_column"]
    time_col = config.get("features", {}).get("time_column", "Time")
    amount_col = config.get("features", {}).get("amount_column", "Amount")

    # 1. Validation de l'intervalle de test_size
    if not (0.0 < test_size < 1.0):
        raise ValueError(
            f"Paramètre 'test_size' invalide : {test_size}. "
            "Il doit être strictement compris entre 0 et 1 (ex: 0.15 pour 15 %)."
        )

    # 2. Validation de l'intervalle de val_size
    if not (0.0 < val_size < 1.0):
        raise ValueError(
            f"Paramètre 'val_size' invalide : {val_size}. "
            "Il doit être strictement compris entre 0 et 1 (ex: 0.15 pour 15 %)."
        )

    # 3. Validation de la somme test_size + val_size
    if (test_size + val_size) >= 1.0:
        raise ValueError(
            f"Somme test_size ({test_size}) + val_size ({val_size}) = {test_size + val_size:.3f} >= 1.0. "
            "La somme doit être strictement inférieure à 1.0 afin de réserver une portion pour l'entraînement."
        )

    # 4. Validation de la présence de la colonne cible et des colonnes clés
    required_cols = [time_col, amount_col, target_col]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Colonnes obligatoires manquantes dans le dataset : {missing_cols}. "
            f"Colonnes requises : {required_cols}. Colonnes disponibles : {list(df.columns[:5])}..."
        )

    # Vérification que la cible contient au moins deux classes distinctes
    unique_targets = df[target_col].nunique()
    if unique_targets < 2:
        raise ValueError(
            f"La colonne cible '{target_col}' ne contient que {unique_targets} classe(s) unique(s). "
            "Deux classes distinctes sont requises pour une classification binaire."
        )


def prepare_dataset(
    config_path: str = "configs/config.yaml",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Charge, valide, nettoie et découpe le dataset en trois jeux stratifiés (70 / 15 / 15).

    Returns:
        (df_train, df_val, df_test)
    """
    config = load_config(config_path)

    raw_path      = Path(config["data"]["raw_path"])
    processed_dir = Path(config["data"]["processed_dir"])
    train_path    = Path(config["data"]["train_path"])
    val_path      = Path(config["data"]["val_path"])
    test_path     = Path(config["data"]["test_path"])
    test_size     = float(config["data"]["test_size"])
    val_size      = float(config["data"]["val_size"])
    target_col    = config["data"]["target_column"]
    random_state  = int(config["project"]["random_state"])

    print("=" * 70)
    print("FRAUDGUARD — INGESTION & DÉCOUPAGE STRATIFIÉ (70 / 15 / 15)")
    print("=" * 70)

    # ── 1. Chargement ────────────────────────────────────────────────
    print(f"\n[1/6] Chargement du fichier brut : {raw_path}")
    if not raw_path.exists():
        raise FileNotFoundError(f"Fichier brut introuvable : {raw_path.resolve()}")

    df_raw = pd.read_csv(raw_path)
    n_initial = df_raw.shape[0]
    print(f"      Dimensions initiales : {n_initial:,} lignes × {df_raw.shape[1]} colonnes")

    # ── 2. Validation des paramètres et colonnes obligatoires ─────────
    print("\n[2/6] Validation des paramètres de split et des colonnes obligatoires...")
    validate_ingestion_inputs(config, df_raw)
    print("      ✓ Cible ('Class'), colonnes clés ('Time', 'Amount') et splits validés avec succès.")

    # ── 3. Vérification stricte des valeurs manquantes ───────────────
    print("\n[3/6] Vérification de l'absence de valeurs manquantes...")
    null_counts = df_raw.isnull().sum()
    total_nulls = null_counts.sum()
    if total_nulls > 0:
        cols_with_nulls = null_counts[null_counts > 0].to_dict()
        raise ValueError(
            f"ERREUR CRITIQUE : {total_nulls} valeur(s) manquante(s) détectée(s) "
            f"dans le dataset brut : {cols_with_nulls}. Arrêt du pipeline."
        )
    print("      ✓ Aucune valeur manquante détectée (0 null).")

    # ── 4. Déduplication stricte ─────────────────────────────────────
    print("\n[4/6] Détection et suppression des doublons stricts...")
    dup_mask = df_raw.duplicated(keep="first")
    dup_count = int(dup_mask.sum())
    print(f"      Nombre de doublons stricts détectés : {dup_count:,}")

    if dup_count > 0:
        dup_by_class = df_raw.loc[dup_mask, target_col].value_counts().sort_index()
        for cls_val, cnt in dup_by_class.items():
            label = "Légitimes" if cls_val == 0 else "Fraudes"
            print(f"        - Classe {cls_val} ({label:9s}) : {cnt:>5,} doublons supprimés")

        df_clean = df_raw.drop_duplicates(keep="first").reset_index(drop=True)
        n_after = df_clean.shape[0]
        print(f"      Dimensions avant déduplication : {n_initial:,} lignes")
        print(f"      Dimensions après déduplication : {n_after:,} lignes")
        print(f"      Total des lignes supprimées    : {n_initial - n_after:,}")
    else:
        df_clean = df_raw.copy()
        n_after = n_initial

    # Distribution globale de la cible après déduplication
    class_counts = df_clean[target_col].value_counts().sort_index()
    total = len(df_clean)
    print(f"\n      Distribution de '{target_col}' après déduplication :")
    for cls_val, cnt in class_counts.items():
        label = "Légitimes" if cls_val == 0 else "Fraudes"
        print(f"        - Classe {cls_val} ({label:9s}) : {cnt:>7,} ({cnt / total * 100:.3f} %)")

    # ── 5. Découpage stratifié en 3 jeux (70 / 15 / 15) ──────────────
    print(f"\n[5/6] Découpage stratifié Train (70 %) / Validation (15 %) / Test (15 %)...")
    print(f"      Paramètres : test_size = {test_size * 100:.1f} % du total, "
          f"val_size = {val_size * 100:.1f} % du total, seed = {random_state}")

    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]

    # Étape A : Extraire le jeu de Test (15 % du total)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Étape B : Découper le reste (85 % du total) en Train (70 %) et Validation (15 %)
    # La proportion relative de Validation dans le reste est : val_size / (1.0 - test_size)
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=relative_val_size,
        stratify=y_temp,
        random_state=random_state,
    )

    # Reconstitution des DataFrames avec leur colonne cible
    df_train = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    df_val   = pd.concat([X_val,   y_val],   axis=1).reset_index(drop=True)
    df_test  = pd.concat([X_test,  y_test],  axis=1).reset_index(drop=True)

    print("\n      Répartition finale des 3 ensembles :")
    for name, df_part, y_part in [
        ("Train",      df_train, y_train),
        ("Validation", df_val,   y_val),
        ("Test",       df_test,  y_test),
    ]:
        n = len(df_part)
        pct_dataset = n / total * 100
        n_fraud = int(y_part.sum())
        pct_fraud = n_fraud / n * 100
        n_legit = n - n_fraud
        pct_legit = n_legit / n * 100
        print(f"        {name:11s} : {n:>7,} lignes ({pct_dataset:5.1f} %) | "
              f"Légitimes : {n_legit:>6,} ({pct_legit:.3f} %) | "
              f"Fraudes : {n_fraud:>3} ({pct_fraud:.3f} %)")

    # ── 6. Sauvegarde des datasets découpés bruts ────────────────────
    processed_dir.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(train_path, index=False)
    df_val.to_csv(val_path, index=False)
    df_test.to_csv(test_path, index=False)

    print(f"\n[6/6] Datasets initiaux sauvegardés dans : {processed_dir.resolve()}/")
    print(f"      ✓ {train_path} ({df_train.shape[0]:,} × {df_train.shape[1]})")
    print(f"      ✓ {val_path} ({df_val.shape[0]:,} × {df_val.shape[1]})")
    print(f"      ✓ {test_path} ({df_test.shape[0]:,} × {df_test.shape[1]})")
    print("=" * 70)

    return df_train, df_val, df_test


if __name__ == "__main__":
    prepare_dataset()
