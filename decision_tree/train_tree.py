"""
train_tree.py - Entraine et evalue l'arbre de decision.

Sorties (dans decision_tree/outputs/) :
    alert_tree.joblib, tree_rules.txt, decision_tree.png, confusion_matrix_tree.png

Usage :  python decision_tree/train_tree.py [--depth 7]
"""
import argparse
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,classification_report)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from alert_core import (FEATURES, LEVELS, OUTPUT_DIR, SCENARIOS_CSV,TREE_PATH)


def main(depth=7, min_leaf=15, seed=42):
    #Vérifier que le dataset existe
    if not SCENARIOS_CSV.exists():
        raise SystemExit("Lance d'abord : python decision_tree/generate_data.py")

    #Charger les données et séparer X et y
    df = pd.read_csv(SCENARIOS_CSV)
    X, y = df[FEATURES], df["alert"]

    #Séparer les données : train 80 % et test 20%
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)

    #Créer et entraîner l'arbre
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_leaf,
                                class_weight="balanced", random_state=seed)
    tree.fit(X_tr, y_tr)

    #Faire des prédictions et évaluer le modèle
    pred = tree.predict(X_te)
    acc = accuracy_score(y_te, pred)

    #Le dataset est divisé en cinq parties.
    cv = cross_val_score(DecisionTreeClassifier(
        max_depth=depth, min_samples_leaf=min_leaf,
        class_weight="balanced", random_state=seed), X, y, cv=5)

    print(f"Train: {len(X_tr)} scenarios | Test: {len(X_te)} scenarios")
    print(f"Test accuracy          : {acc * 100:.1f} %")
    print(f"5-fold cross-validation: {cv.mean() * 100:.1f} % (+/- {cv.std() * 100:.1f})")
    print(classification_report(y_te, pred, labels=LEVELS, zero_division=0))

    #Sauvegarder le modèle et les résultats
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    #Sauvegarder le modèle dans alert_tree.joblib.
    joblib.dump(tree, TREE_PATH)

    #Sauvegarder les règles
    (OUTPUT_DIR / "tree_rules.txt").write_text(
        export_text(tree, feature_names=FEATURES), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(20, 9))

    #Générer les graphiques :decision_tree.png.
    plot_tree(tree, feature_names=FEATURES, class_names=list(tree.classes_),
            filled=True, rounded=True, fontsize=8, ax=ax)
    fig.savefig(OUTPUT_DIR / "decision_tree.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5))

    #Génère la matrice de confusion dans confusion_matrix_tree.png.
    ConfusionMatrixDisplay.from_predictions(
        y_te, pred, labels=LEVELS, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Matrice de confusion (test)")
    fig.savefig(OUTPUT_DIR / "confusion_matrix_tree.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Arbre sauvegarde -> {TREE_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=7)
    args = ap.parse_args()
    main(depth=args.depth)
