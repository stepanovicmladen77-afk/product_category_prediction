import os
import re
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC


FEATURE_COLS = [
    "char_len",
    "word_count",
    "digit_count",
    "has_digits",
    "upper_words",
    "special_chars",
    "max_word_len",
]


def clean_title(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["clean_title"] = df["Product Title"].apply(clean_title)
    df["char_len"] = df["Product Title"].str.len()
    df["word_count"] = df["Product Title"].apply(lambda s: len(s.split()))
    df["digit_count"] = df["Product Title"].apply(lambda s: sum(c.isdigit() for c in s))
    df["has_digits"] = (df["digit_count"] > 0).astype(int)
    df["upper_words"] = df["Product Title"].apply(
        lambda s: sum(1 for w in s.split() if len(w) > 1 and w.isupper())
    )
    df["special_chars"] = df["Product Title"].apply(
        lambda s: sum(1 for c in s if not c.isalnum() and not c.isspace())
    )
    df["max_word_len"] = df["Product Title"].apply(
        lambda s: max((len(w) for w in s.split()), default=0)
    )
    return df


def find_dataset_path() -> Path:
    candidates = [
        Path("data/products.csv"),
        Path("products.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Nije pronađen 'products.csv' u 'data/' niti u root folderu.")


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [col.strip() for col in df.columns]

    df_clean = df.dropna(subset=["Product Title", "Category Label"]).copy()
    df_clean["Product Title"] = df_clean["Product Title"].astype(str).str.strip()
    df_clean["Category Label"] = df_clean["Category Label"].astype(str).str.strip()
    df_clean = df_clean[df_clean["Product Title"] != ""]

    class_counts = df_clean["Category Label"].value_counts()
    valid_classes = class_counts[class_counts >= 2].index
    df_clean = df_clean[df_clean["Category Label"].isin(valid_classes)].copy()

    return add_features(df_clean)


def build_pipeline(classifier) -> Pipeline:
    preprocessor = FeatureUnion([
        (
            "tfidf_word",
            ColumnTransformer([
                (
                    "word",
                    TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True),
                    "clean_title",
                )
            ]),
        ),
        (
            "tfidf_char",
            ColumnTransformer([
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(3, 5), max_features=30000, sublinear_tf=True
                    ),
                    "clean_title",
                )
            ]),
        ),
        (
            "num_features",
            ColumnTransformer([
                ("scale", MaxAbsScaler(), FEATURE_COLS)
            ]),
        ),
    ])

    return Pipeline([
        ("prep", preprocessor),
        ("clf", classifier),
    ])


def main():
    csv_path = find_dataset_path()
    print(f"Učitavanje podataka sa: {csv_path}")
    df_clean = load_and_clean_data(csv_path)
    print(f"Broj redaka nakon čišćenja: {len(df_clean)} | Broj kategorija: {df_clean['Category Label'].nunique()}")

    X = df_clean[["clean_title"] + FEATURE_COLS]
    y = df_clean["Category Label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=2.0),
        "LinearSVC": LinearSVC(C=1.0, random_state=42),
    }

    best_name = None
    best_score = -1.0
    best_pipe = None
    best_preds = None

    for name, clf in candidates.items():
        pipe = build_pipeline(clf)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")

        if macro_f1 > best_score:
            best_score = macro_f1
            best_name = name
            best_pipe = pipe
            best_preds = preds

    print(f"\nNajbolji model: {best_name} (Macro F1: {best_score:.4f})")
    print("\nKlasifikacioni izveštaj najboljeg modela:")
    print(classification_report(y_test, best_preds, zero_division=0))

    # Ponovno treniranje na celom očišćenom skupu i čuvanje u .pkl
    best_pipe.fit(X, y)
    os.makedirs("models", exist_ok=True)
    model_path = Path("models/category_classifier.pkl")

    joblib.dump(
        {
            "model": best_pipe,
            "model_name": best_name,
            "feature_cols": FEATURE_COLS,
        },
        model_path,
    )
    print(f"\nModel je sačuvan u: {model_path}")


if __name__ == "__main__":
    main()