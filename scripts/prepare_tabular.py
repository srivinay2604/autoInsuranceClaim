import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
# Try multiple possible locations for the CSV file
POSSIBLE_CSV_PATHS = [
    ROOT / "data" / "raw" / "tabular" / "insurance fraud claims.csv",
    Path("D:/PSG/Semester 5/Machine Learning/Project/AutoInsuranceClaimTriage/tabular/insurance fraud claims.csv"),
    ROOT / "data" / "raw" / "insurance fraud claims.csv"
]

OUT_DIR = ROOT / "data" / "processed"

def find_csv_file():
    """Find the CSV file in possible locations"""
    for path in POSSIBLE_CSV_PATHS:
        if path.exists():
            return path
    return None

TARGET_COL = "fraud_reported"
OUT_TARGET = "fraud_label"

def normalize_label(x):
    if pd.isna(x): return None
    s = str(x).strip().lower()
    if s in {"yes", "y", "1", "true"}:
        return 1
    if s in {"no", "n", "0", "false"}:
        return 0
    return None

def main():
    # Find CSV file
    CSV_IN = find_csv_file()
    if CSV_IN is None:
        print("CSV file not found in any of the expected locations:")
        for path in POSSIBLE_CSV_PATHS:
            print(f"  - {path}")
        raise FileNotFoundError("Please ensure the CSV file is in one of the expected locations")
    
    print(f"Loading data from: {CSV_IN}")
    df = pd.read_csv(CSV_IN)

    # Create binary target
    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected '{TARGET_COL}' column in {CSV_IN}. Available columns: {list(df.columns)}")

    df[OUT_TARGET] = df[TARGET_COL].apply(normalize_label)
    if df[OUT_TARGET].isna().any():
        print("[WARN] Some rows have unknown/invalid target labels; dropping them.")
        df = df.dropna(subset=[OUT_TARGET])

    # Simple feature hygiene: keep a copy as 'tabular_full.csv'
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "tabular_full.csv", index=False)

    # Train/val/test split (stratified)
    y = df[OUT_TARGET].astype(int)
    df_train, df_temp, y_train, y_temp = train_test_split(
        df, y, test_size=0.3, random_state=42, stratify=y
    )
    df_val, df_test, y_val, y_test = train_test_split(
        df_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    df_train.to_csv(OUT_DIR / "tabular_train.csv", index=False)
    df_val.to_csv(OUT_DIR / "tabular_val.csv", index=False)
    df_test.to_csv(OUT_DIR / "tabular_test.csv", index=False)

    print(f"[OK] Train/Val/Test shapes: {df_train.shape}, {df_val.shape}, {df_test.shape}")
    print(f"[OK] Wrote to {OUT_DIR}")

if __name__ == "__main__":
    main()
