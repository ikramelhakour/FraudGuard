"""
FraudGuard — Module d'Évaluation des Modèles et Sélection du Champion.

Rôle :
  1. Évaluer les modèles sur le jeu de Validation (42 559 lignes, 71 fraudes).
  2. Calculer le PR-AUC (Average Precision) et le ROC-AUC.
  3. Optimiser le seuil de classification tau* sur la Validation (maximisation du F1-score).
  4. Sélectionner le Modèle Champion et le copier dans models/champion_model.joblib.
  5. Sauvegarder le seuil optimal et les métadonnées dans models/threshold.json.
  6. Évaluer le Champion sur le jeu de Test (sanctuaire inviolé) avec le seuil fixé.
"""

from pathlib import Path
import json
import shutil
import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
)


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Charge le fichier de configuration YAML du projet."""
    path = Path(config_path)
    if not path.exists():
        path = Path(__file__).resolve().parents[2] / config_path
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_feature_and_target(
    df: pd.DataFrame, target_col: str = "Class"
) -> tuple[pd.DataFrame, pd.Series]:
    """Isole les features d'entrée et la variable cible."""
    excluded_cols = {"Time", target_col}
    feature_cols = [c for c in df.columns if c not in excluded_cols]
    pca_cols = sorted([c for c in feature_cols if c.startswith("V") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    other_cols = [c for c in feature_cols if c not in pca_cols]
    ordered_cols = pca_cols + sorted(other_cols)
    return df[ordered_cols], df[target_col]


def find_optimal_threshold(
    y_true: np.ndarray, y_proba: np.ndarray
) -> tuple[float, float, float, float]:
    """
    Optimise le seuil de décision sur la courbe Precision-Recall pour maximiser le F1-score.
    Retourne (best_threshold, best_f1, precision_at_best, recall_at_best).
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    # Éviter la division par zéro sur F1
    denom = precisions + recalls
    f1_scores = np.divide(
        2 * precisions * recalls,
        denom,
        out=np.zeros_like(precisions),
        where=denom > 0,
    )
    # L'indice de meilleur seuil (thresholds a une dimension de moins que precisions/recalls)
    best_idx = int(np.argmax(f1_scores[:-1])) if len(thresholds) > 0 else 0
    best_threshold = float(thresholds[best_idx]) if len(thresholds) > 0 else 0.5
    best_f1 = float(f1_scores[best_idx])
    best_precision = float(precisions[best_idx])
    best_recall = float(recalls[best_idx])

    return best_threshold, best_f1, best_precision, best_recall


def evaluate_models_on_validation(
    models: dict, X_val: pd.DataFrame, y_val: pd.Series
) -> tuple[dict, str]:
    """
    Évalue chaque modèle sur le jeu de validation et sélectionne le champion.
    """
    results = {}
    best_pr_auc = -1.0
    champion_name = None

    print("\n" + "-" * 70)
    print("1. ÉVALUATION COMPARATIVE SUR LE JEU DE VALIDATION (42 559 lignes)")
    print("-" * 70)

    for name, model in models.items():
        # Probabilités de la classe positive (Fraude)
        y_proba = model.predict_proba(X_val)[:, 1]

        # Métriques globales indépendantes du seuil
        pr_auc = float(average_precision_score(y_val, y_proba))
        roc_auc = float(roc_auc_score(y_val, y_proba))

        # Recherche du seuil optimal maximisant le F1 sur la validation
        opt_th, opt_f1, opt_prec, opt_rec = find_optimal_threshold(y_val.to_numpy(), y_proba)

        # Métriques au seuil par défaut (0.5) pour comparaison
        y_pred_default = (y_proba >= 0.5).astype(int)
        cm_default = confusion_matrix(y_val, y_pred_default)
        prec_default = float(cm_default[1, 1] / max(cm_default[0, 1] + cm_default[1, 1], 1))
        rec_default = float(cm_default[1, 1] / max(cm_default[1, 0] + cm_default[1, 1], 1))
        f1_default = 2 * prec_default * rec_default / max(prec_default + rec_default, 1e-9)

        results[name] = {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "optimal_threshold": opt_th,
            "f1_at_opt_threshold": opt_f1,
            "precision_at_opt_threshold": opt_prec,
            "recall_at_opt_threshold": opt_rec,
            "f1_at_default_05": f1_default,
            "precision_at_default_05": prec_default,
            "recall_at_default_05": rec_default,
        }

        print(f"\n[*] Modèle : {name}")
        print(f"    • PR-AUC (Average Precision) : {pr_auc:.4f}  (Métrique clé)")
        print(f"    • ROC-AUC                     : {roc_auc:.4f}")
        print(f"    • Au seuil par défaut (0.50)  : F1 = {f1_default:.4f} | Rappel = {rec_default:.4f} | Précision = {prec_default:.4f}")
        print(f"    • Au seuil optimal ({opt_th:.4f}) : F1 = {opt_f1:.4f} | Rappel = {opt_rec:.4f} | Précision = {opt_prec:.4f}")

        # Sélection basée sur le PR-AUC puis le F1 optimal
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            champion_name = name

    print("\n" + "=" * 70)
    print(f"🏆 MODÈLE CHAMPION SÉLECTIONNÉ : {champion_name} (PR-AUC = {best_pr_auc:.4f})")
    print("=" * 70)

    return results, champion_name


def evaluate_champion_on_test(
    champion_model,
    champion_name: str,
    optimal_threshold: float,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """
    Évaluation finale du Modèle Champion sur le jeu de Test (sanctuaire inviolé).
    Applique le seuil optimal découvert sur la validation sans aucune retouche.
    """
    print("\n" + "-" * 70)
    print("2. ÉPREUVE DE VÉRITÉ FINALE : ÉVALUATION SUR LE JEU DE TEST (42 559 lignes)")
    print("-" * 70)

    y_proba = champion_model.predict_proba(X_test)[:, 1]
    y_pred_opt = (y_proba >= optimal_threshold).astype(int)

    pr_auc = float(average_precision_score(y_test, y_proba))
    roc_auc = float(roc_auc_score(y_test, y_proba))
    cm = confusion_matrix(y_test, y_pred_opt)
    tn, fp, fn, tp = cm.ravel()

    precision = float(tp / max(tp + fp, 1))
    recall = float(tp / max(tp + fn, 1))
    f1 = float(2 * precision * recall / max(precision + recall, 1e-9))

    print(f"\n[*] Résultats du Champion '{champion_name}' au seuil fixé ({optimal_threshold:.4f}) :")
    print(f"    • PR-AUC Test  : {pr_auc:.4f}")
    print(f"    • ROC-AUC Test : {roc_auc:.4f}")
    print(f"    • Précision    : {precision:.4f} ({precision * 100:.1f} % des alertes sont de vraies fraudes)")
    print(f"    • Rappel       : {recall:.4f} ({recall * 100:.1f} % de toutes les fraudes interceptées)")
    print(f"    • F1-Score     : {f1:.4f}")

    print("\n[*] Matrice de Confusion sur le Test (Total = 42 559) :")
    print(f"    ┌───────────────────────────────────┬───────────────────────────────────┐")
    print(f"    │ Vrais Négatifs (Légitimes OK)     │ Faux Positifs (Fausses Alertes)   │")
    print(f"    │ TN = {tn:>6,}                      │ FP = {fp:>6,}                      │")
    print(f"    ├───────────────────────────────────┼───────────────────────────────────┤")
    print(f"    │ Faux Négatifs (Fraudes Manquées)  │ Vrais Positifs (Fraudes Bloquées) │")
    print(f"    │ FN = {fn:>6,}                      │ TP = {tp:>6,}                      │")
    print(f"    └───────────────────────────────────┴───────────────────────────────────┘")

    print("\n[*] Rapport de classification complet :")
    print(classification_report(y_test, y_pred_opt, target_names=["Légitime (0)", "Fraude (1)"], digits=4))

    return {
        "test_pr_auc": pr_auc,
        "test_roc_auc": roc_auc,
        "test_precision": precision,
        "test_recall": recall,
        "test_f1": f1,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate_and_register_champion(config_path: str = "configs/config.yaml") -> dict:
    """
    Pipeline complet d'évaluation, sélection et enregistrement du Champion.
    """
    config = load_config(config_path)
    output_dir = Path(config["models"]["output_dir"])
    val_path = Path(config["data"]["val_preprocessed_path"])
    test_path = Path(config["data"]["test_preprocessed_path"])
    target_col = config["data"]["target_column"]
    champion_path = Path(config["models"]["champion_model_path"])
    threshold_path = Path(config["models"]["threshold_path"])

    print("=" * 70)
    print("FRAUDGUARD — ÉVALUATION & SÉLECTION DU MODÈLE CHAMPION")
    print("=" * 70)

    # 1. Chargement des modèles
    model_files = {
        "LogisticRegression": output_dir / "logistic_regression.joblib",
        "RandomForest": output_dir / "random_forest.joblib",
        "XGBoost": output_dir / "xgboost.joblib",
    }
    models = {}
    for name, p in model_files.items():
        if not p.exists():
            raise FileNotFoundError(f"Modèle introuvable : {p.resolve()}. Lancez train_model.py d'abord.")
        models[name] = joblib.load(p)

    # 2. Chargement des données de Validation et Test
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    X_val, y_val = get_feature_and_target(df_val, target_col)
    X_test, y_test = get_feature_and_target(df_test, target_col)

    # 3. Évaluation sur Validation et sélection du Champion
    val_results, champion_name = evaluate_models_on_validation(models, X_val, y_val)
    champion_model = models[champion_name]
    optimal_th = val_results[champion_name]["optimal_threshold"]

    # 4. Évaluation sur Test
    test_results = evaluate_champion_on_test(
        champion_model, champion_name, optimal_th, X_test, y_test
    )

    # 5. Enregistrement du Modèle Champion et du Seuil
    champion_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion_model, champion_path)
    print(f"\n[*] Enregistrement des artefacts de production :")
    print(f"    ✓ Modèle Champion sauvegardé : {champion_path}")

    threshold_metadata = {
        "champion_model_name": champion_name,
        "optimal_threshold": round(optimal_th, 4),
        "validation_metrics": {
            "pr_auc": round(val_results[champion_name]["pr_auc"], 4),
            "roc_auc": round(val_results[champion_name]["roc_auc"], 4),
            "f1": round(val_results[champion_name]["f1_at_opt_threshold"], 4),
            "recall": round(val_results[champion_name]["recall_at_opt_threshold"], 4),
            "precision": round(val_results[champion_name]["precision_at_opt_threshold"], 4),
        },
        "test_metrics": {
            "pr_auc": round(test_results["test_pr_auc"], 4),
            "roc_auc": round(test_results["test_roc_auc"], 4),
            "f1": round(test_results["test_f1"], 4),
            "recall": round(test_results["test_recall"], 4),
            "precision": round(test_results["test_precision"], 4),
            "confusion_matrix": test_results["confusion_matrix"],
        },
    }

    with open(threshold_path, "w", encoding="utf-8") as f:
        json.dump(threshold_metadata, f, indent=2)
    print(f"    ✓ Métadonnées et seuil sauvegardés : {threshold_path}")
    print("=" * 70)

    return threshold_metadata


if __name__ == "__main__":
    evaluate_and_register_champion()

