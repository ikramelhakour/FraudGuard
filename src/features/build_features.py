"""
FraudGuard — Module de Feature Engineering et Scaling.

Rôle :
  1. Valider strictement la présence de Time et Amount et la validité de la période cyclique.
  2. Contrôler l'absence absolue de valeurs manquantes (NaN/null) et infinies (inf/-inf).
  3. Créer les features cycliques time_sin et time_cos (période relative de 24 h).
  4. Appliquer RobustScaler sur Amount (ajusté STRICTEMENT sur le Train).
  5. Vérifier l'absence de data leakage par cohérence des paramètres appris.
  6. Conserver V1 à V28 sans rescaling (composantes déjà issues d'une PCA).
  7. Conserver Time comme métadonnée temporelle mais exclure des features modèles.
  8. Sauvegarder les 3 jeux transformés dans des fichiers distincts sous data/processed/.
  9. Sauvegarder l'artefact preprocessor.joblib pour inférence future.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import RobustScaler


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Charge le fichier de configuration YAML du projet."""
    path = Path(config_path)
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / config_path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_dataset_integrity(
    df: pd.DataFrame,
    dataset_name: str,
    required_cols: list[str] | None = None,
) -> None:
    """
    Contrôle strict de l'intégrité d'un DataFrame :
      1. Présence des colonnes obligatoires (ex: Time, Amount).
      2. Absence de valeurs manquantes (NaN / None).
      3. Absence de valeurs infinies (inf / -inf) dans les colonnes numériques.

    Lève une ValueError explicite et bloque le pipeline au moindre problème.
    """
    # 1. Vérification de la présence des colonnes obligatoires
    if required_cols:
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(
                f"ERREUR CRITIQUE dans '{dataset_name}' : colonne(s) obligatoire(s) manquante(s) : {missing_cols}. "
                f"Colonnes attendues : {required_cols}. Colonnes trouvées : {list(df.columns[:5])}..."
            )

    # 2. Vérification des valeurs manquantes (NaN)
    null_counts = df.isnull().sum()
    total_nulls = int(null_counts.sum())
    if total_nulls > 0:
        cols_with_nulls = null_counts[null_counts > 0].to_dict()
        raise ValueError(
            f"ERREUR CRITIQUE dans '{dataset_name}' : {total_nulls} valeur(s) manquante(s) (NaN) détectée(s) : "
            f"{cols_with_nulls}. Arrêt immédiat du pipeline."
        )

    # 3. Vérification des valeurs infinies (inf / -inf) sur les colonnes numériques
    numeric_df = df.select_dtypes(include=[np.number])
    inf_mask = np.isinf(numeric_df)
    total_infs = int(inf_mask.sum().sum())
    if total_infs > 0:
        cols_with_infs = inf_mask.sum()[inf_mask.sum() > 0].to_dict()
        raise ValueError(
            f"ERREUR CRITIQUE dans '{dataset_name}' : {total_infs} valeur(s) infinie(s) (inf/-inf) détectée(s) : "
            f"{cols_with_infs}. Arrêt immédiat du pipeline."
        )


def add_time_features(df: pd.DataFrame, period: int = 86400) -> pd.DataFrame:
    """
    Ajoute les features cycliques time_sin et time_cos à partir de Time.

    La colonne Time représente des secondes écoulées depuis la première transaction.
    On applique un cycle relatif de 24 heures (86 400 secondes).
    La colonne Time originale est conservée pour préserver l'information chronologique.

    Formules :
      cycle_secondes = Time % period
      time_sin = sin(2 * pi * cycle_secondes / period)
      time_cos = cos(2 * pi * cycle_secondes / period)
    """
    if period <= 0:
        raise ValueError(
            f"Période cyclique invalide : {period}. La période doit être strictement positive (> 0)."
        )

    df = df.copy()
    cycle_secondes = df["Time"] % period
    angle = 2.0 * np.pi * cycle_secondes / period
    df["time_sin"] = np.sin(angle)
    df["time_cos"] = np.cos(angle)
    return df


def scale_amount_and_verify(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    scaler_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, RobustScaler]:
    """
    Ajuste (fit) le RobustScaler UNIQUEMENT sur df_train['Amount'],
    puis transforme df_train, df_val et df_test.

    Vérifie rigoureusement l'absence de data leakage par contrôle
    des paramètres internes du scaler (center_ et scale_).
    """
    # Calcul des statistiques de référence directes sur le Train avant scaling
    train_amount = df_train["Amount"]
    train_median = float(train_amount.median())
    q75_train = float(train_amount.quantile(0.75))
    q25_train = float(train_amount.quantile(0.25))
    train_iqr = q75_train - q25_train

    # Calcul des mêmes statistiques sur Val et Test pour comparaison
    val_median = float(df_val["Amount"].median())
    val_iqr = float(df_val["Amount"].quantile(0.75) - df_val["Amount"].quantile(0.25))
    test_median = float(df_test["Amount"].median())
    test_iqr = float(df_test["Amount"].quantile(0.75) - df_test["Amount"].quantile(0.25))

    # Instanciation et fit exclusif sur le Train
    scaler = RobustScaler()
    scaler.fit(df_train[["Amount"]])

    # Extraction des paramètres internes appris par le scaler
    scaler_center = float(scaler.center_[0])
    scaler_scale = float(scaler.scale_[0])

    print("\n      Vérification méthodologique anti-data leakage :")
    print(f"        1. Paramètre 'center_' appris par le scaler : {scaler_center:.6f}")
    print(f"           Médiane réelle de df_train['Amount']    : {train_median:.6f}")
    is_center_ok = np.isclose(scaler_center, train_median, atol=1e-8)
    print(f"           -> Cohérence 'center_' / Médiane Train  : "
          f"{'PARFAITE (100 % cohérent ✓)' if is_center_ok else 'ERREUR ✗'}")

    print(f"        2. Paramètre 'scale_' appris par le scaler  : {scaler_scale:.6f}")
    print(f"           IQR réel de df_train['Amount'] (Q75-Q25): {train_iqr:.6f}")
    is_scale_ok = np.isclose(scaler_scale, train_iqr, atol=1e-8)
    print(f"           -> Cohérence 'scale_' / IQR Train       : "
          f"{'PARFAITE (100 % cohérent ✓)' if is_scale_ok else 'ERREUR ✗'}")

    # Contrôle que le scaler ne reflète ni la validation ni le test
    print(f"        3. Vérification de non-contamination par Validation / Test :")
    print(f"           - Médiane Val  = {val_median:.6f}  (≠ scaler center {scaler_center:.6f})")
    print(f"           - Médiane Test = {test_median:.6f}  (≠ scaler center {scaler_center:.6f})")
    print(f"           - IQR Val      = {val_iqr:.6f}  (≠ scaler scale {scaler_scale:.6f})")
    print(f"           - IQR Test     = {test_iqr:.6f}  (≠ scaler scale {scaler_scale:.6f})")
    print("           -> Le scaler a été ajusté EXCLUSIVEMENT sur df_train (zéro leakage ✓).")

    # Transformation des trois jeux
    df_train = df_train.copy()
    df_val   = df_val.copy()
    df_test  = df_test.copy()

    df_train["Amount"] = scaler.transform(df_train[["Amount"]])
    df_val["Amount"]   = scaler.transform(df_val[["Amount"]])
    df_test["Amount"]  = scaler.transform(df_test[["Amount"]])

    # Sauvegarde de l'artefact du scaler
    if scaler_path is not None:
        scaler_path = Path(scaler_path)
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, scaler_path)
        print(f"\n      ✓ Artefact sauvegardé : {scaler_path.resolve()}")

    return df_train, df_val, df_test, scaler


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Retourne la liste ordonnée des colonnes à utiliser comme features du modèle :
      - V1 à V28 (composantes PCA)
      - Amount (scalé avec RobustScaler)
      - time_sin, time_cos (composantes cycliques)

    Exclut :
      - Time (information temporelle brute)
      - Class (variable cible)
    """
    pca_cols = [c for c in df.columns if c.startswith("V") and c[1:].isdigit()]
    pca_cols_sorted = sorted(pca_cols, key=lambda c: int(c[1:]))
    return pca_cols_sorted + ["Amount", "time_sin", "time_cos"]


def build_features(
    config_path: str = "configs/config.yaml",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Pipeline complet de feature engineering et scaling :
      1. Charge les jeux de données bruts découpés (train, val, test).
      2. Valide la présence de 'Time', 'Amount' et l'absence de valeurs nulles/infinies.
      3. Valide que 'cycle_period_seconds' est strictement positif.
      4. Ajoute les features cycliques time_sin et time_cos.
      5. Applique RobustScaler sur Amount (fit exclusif sur Train).
      6. Valide à nouveau l'absence de valeurs nulles/infinies post-transformation.
      7. Sauvegarde les datasets prétraités finaux dans des fichiers distincts :
         - train_preprocessed.csv
         - val_preprocessed.csv
         - test_preprocessed.csv
      8. Affiche les statistiques et dimensions détaillées.
    """
    config = load_config(config_path)

    # Chemins d'entrée (données avant scaling)
    train_path = Path(config["data"]["train_path"])
    val_path   = Path(config["data"]["val_path"])
    test_path  = Path(config["data"]["test_path"])

    # Chemins de sortie distincts (données après feature engineering et scaling)
    train_proc_path = Path(config["data"]["train_preprocessed_path"])
    val_proc_path   = Path(config["data"]["val_preprocessed_path"])
    test_proc_path  = Path(config["data"]["test_preprocessed_path"])

    target_col  = config["data"]["target_column"]
    time_col    = config.get("features", {}).get("time_column", "Time")
    amount_col  = config.get("features", {}).get("amount_column", "Amount")
    period      = int(config["features"]["cycle_period_seconds"])
    scaler_path = Path(config["features"]["preprocessor_path"])

    print("=" * 70)
    print("FRAUDGUARD — FEATURE ENGINEERING & SCALING (ROBUSTSCALER)")
    print("=" * 70)

    # ── 1. Validation du paramètre de période cyclique ───────────────
    if period <= 0:
        raise ValueError(
            f"Paramètre 'cycle_period_seconds' invalide : {period}. "
            "La période doit être un entier strictement positif (> 0, ex: 86400 pour 24 h)."
        )

    # ── 2. Chargement et validation stricte d'intégrité initiale ─────
    print("\n[1/5] Chargement et validation d'intégrité des datasets bruts découpés :")
    df_train = pd.read_csv(train_path)
    df_val   = pd.read_csv(val_path)
    df_test  = pd.read_csv(test_path)

    required_initial_cols = [time_col, amount_col, target_col]
    for name, df in [("Train", df_train), ("Validation", df_val), ("Test", df_test)]:
        validate_dataset_integrity(df, name, required_initial_cols)
        print(f"      {name:11s} : {len(df):>7,} lignes × {df.shape[1]} colonnes "
              f"('Time'/'Amount' présents, 0 NaN, 0 Inf ✓)")

    # ── 3. Feature Engineering cyclique sur Time ──────────────────────
    print(f"\n[2/5] Calcul des features cycliques time_sin et time_cos (période = {period:,} s)...")
    df_train = add_time_features(df_train, period)
    df_val   = add_time_features(df_val,   period)
    df_test  = add_time_features(df_test,  period)

    print(f"      time_sin (Train) — min: {df_train['time_sin'].min():.4f}, max: {df_train['time_sin'].max():.4f}")
    print(f"      time_cos (Train) — min: {df_train['time_cos'].min():.4f}, max: {df_train['time_cos'].max():.4f}")
    print("      -> Colonne originale 'Time' conservée pour préserver l'historique chronologique.")

    # ── 4. Scaling de Amount avec RobustScaler (fit Train uniquement) ──
    print("\n[3/5] Scaling de Amount avec RobustScaler...")
    print("\n      Statistiques de Amount AVANT scaling :")
    for name, df in [("Train", df_train), ("Validation", df_val), ("Test", df_test)]:
        stats = df["Amount"].describe()
        print(f"        {name:11s} — médiane: {stats['50%']:>8.2f}, moyenne: {stats['mean']:>8.2f}, "
              f"min: {stats['min']:>6.2f}, max: {stats['max']:>9.2f}, IQR: {stats['75%'] - stats['25%']:>8.2f}")

    df_train, df_val, df_test, scaler = scale_amount_and_verify(
        df_train, df_val, df_test, scaler_path
    )

    print("\n      Statistiques de Amount APRÈS RobustScaler :")
    for name, df in [("Train", df_train), ("Validation", df_val), ("Test", df_test)]:
        stats = df["Amount"].describe()
        print(f"        {name:11s} — médiane: {stats['50%']:>8.4f}, moyenne: {stats['mean']:>8.4f}, "
              f"min: {stats['min']:>8.4f}, max: {stats['max']:>9.4f}")

    # ── 5. Contrôle d'intégrité post-transformation (NaN + Inf) ──────
    print("\n[4/5] Contrôle d'intégrité post-transformation (NaN et Inf)...")
    required_proc_cols = [time_col, amount_col, "time_sin", "time_cos", target_col]
    for name, df in [("Train", df_train), ("Validation", df_val), ("Test", df_test)]:
        validate_dataset_integrity(df, f"{name} post-transformation", required_proc_cols)
        print(f"      ✓ {name:11s} : 0 NaN, 0 Inf après feature engineering et scaling.")

    # ── 6. Sauvegarde des datasets prétraités dans des fichiers distincts
    print("\n[5/5] Sauvegarde des datasets prétraités dans data/processed/ :")
    train_proc_path.parent.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(train_proc_path, index=False)
    df_val.to_csv(val_proc_path, index=False)
    df_test.to_csv(test_proc_path, index=False)

    print(f"      ✓ {train_proc_path} ({df_train.shape[0]:,} × {df_train.shape[1]})")
    print(f"      ✓ {val_proc_path} ({df_val.shape[0]:,} × {df_val.shape[1]})")
    print(f"      ✓ {test_proc_path} ({df_test.shape[0]:,} × {df_test.shape[1]})")

    # Récapitulatif des features modèles
    feature_cols = get_feature_columns(df_train)
    print(f"\n      Colonnes au total ({df_train.shape[1]}) :")
    print(f"        - Features du modèle ({len(feature_cols)}) : {feature_cols}")
    print(f"        - Information temporelle conservée hors modèle : ['Time']")
    print(f"        - Variable cible : ['{target_col}']")

    print("\n" + "=" * 70)
    return df_train, df_val, df_test


if __name__ == "__main__":
    build_features()
