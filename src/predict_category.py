from pathlib import Path
import joblib
import pandas as pd
from train_model import clean_title


MODEL_PATH = Path("models/category_classifier.pkl")


def build_input_row(title: str) -> pd.DataFrame:
    raw = str(title).strip()
    return pd.DataFrame([{
        "clean_title": clean_title(raw),
        "char_len": len(raw),
        "word_count": len(raw.split()),
        "digit_count": sum(c.isdigit() for c in raw),
        "has_digits": int(any(c.isdigit() for c in raw)),
        "upper_words": sum(1 for w in raw.split() if len(w) > 1 and w.isupper()),
        "special_chars": sum(1 for c in raw if not c.isalnum() and not c.isspace()),
        "max_word_len": max((len(w) for w in raw.split()), default=0),
    }])


def load_model(model_path: Path = MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model nije pronađen na '{model_path}'. Prvo pokreni: python src/train_model.py"
        )
    return joblib.load(model_path)


def main():
    bundle = load_model()
    model = bundle["model"]

    print("==========================================")
    print(" Predikcija kategorije proizvoda")
    print(" Unesi naziv proizvoda (ili 'exit' za kraj)")
    print("==========================================\n")

    while True:
        try:
            title = input("Naziv proizvoda: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKraj.")
            break

        if not title:
            print("Unesi naziv proizvoda.\n")
            continue

        if title.lower() in {"exit", "quit", "izlaz"}:
            print("Doviđenja!")
            break

        prediction = model.predict(build_input_row(title))[0]
        print(f"Predviđena kategorija: {prediction}\n")


if __name__ == "__main__":
    main()