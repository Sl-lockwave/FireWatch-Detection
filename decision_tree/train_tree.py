"""
Train and evaluate the alert decision tree (scikit-learn).

Run from the repo root, after generate_data.py:
    python decision_tree/train_tree.py
    python decision_tree/train_tree.py --max-depth 5
"""

import argparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from alert_core import DATA_DIR, FEATURES, LEVELS, OUT_DIR, TREE_PATH


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-depth", type=int, default=9)
    parser.add_argument("--min-leaf", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(DATA_DIR / "scenarios.csv")
    X, y = df[FEATURES], df["niveau_alerte"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=args.seed)

    model = DecisionTreeClassifier(max_depth=args.max_depth,
                                   min_samples_leaf=args.min_leaf,
                                   class_weight="balanced",
                                   random_state=args.seed)
    model.fit(X_train, y_train)

    # ------------------------------------------------------------ evaluation
    y_pred = model.predict(X_test)
    print(f"Train accuracy : {model.score(X_train, y_train):.3f}")
    print(f"Test accuracy  : {model.score(X_test, y_test):.3f}")
    cv = cross_val_score(DecisionTreeClassifier(
        max_depth=args.max_depth, min_samples_leaf=args.min_leaf,
        class_weight="balanced", random_state=args.seed), X, y, cv=5)
    print(f"5-fold CV      : {cv.mean():.3f} (+/- {cv.std():.3f})\n")
    print(classification_report(y_test, y_pred, labels=LEVELS, zero_division=0))

    print("Feature importances:")
    for name, imp in sorted(zip(FEATURES, model.feature_importances_),
                            key=lambda t: -t[1]):
        print(f"  {name:18s} {imp:.3f}")

    # ----------------------------------------------------------------- files
    OUT_DIR.mkdir(exist_ok=True)

    rules = export_text(model, feature_names=FEATURES)
    (OUT_DIR / "tree_rules.txt").write_text(rules, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, labels=LEVELS,
                                            cmap="Blues", ax=ax)
    ax.set_title("Matrice de confusion (jeu de test)")
    plt.savefig(OUT_DIR / "confusion_matrix_tree.png", dpi=120, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(26, 12))
    plot_tree(model, feature_names=FEATURES, class_names=list(model.classes_),
              filled=True, rounded=True, fontsize=7, max_depth=4)
    plt.savefig(OUT_DIR / "decision_tree.png", dpi=110, bbox_inches="tight")
    plt.close()

    joblib.dump({"model": model, "features": FEATURES}, TREE_PATH)
    print(f"\nSaved model -> {TREE_PATH}")
    print(f"Saved rules / plots -> {OUT_DIR}")


if __name__ == "__main__":
    main()