"""
automate_Muammar_Zain_Z.A.py
=====================
Otomatisasi tahap data preprocessing untuk dataset Credit Scoring.

Script ini merupakan konversi dari notebook eksperimen
(Eksperimen_NamaSiswa.ipynb). Tahapan preprocessing-nya sama persis,
namun distrukturkan dalam bentuk fungsi sehingga dapat dijalankan ulang
secara otomatis (mis. melalui GitHub Actions).

Cara pakai (CLI):
    python automate_Muammar_Zain_Z.A.py \
        --input credit_scoring_raw.csv \
        --output preprocessing/credit_scoring_preprocessing

Cara pakai (import):
    from automate_Muammar_Zain_Z.A import preprocess_data
    X_train, X_test, y_train, y_test = preprocess_data("credit_scoring_raw.csv")
"""

import argparse
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Konstanta konfigurasi preprocessing
# --------------------------------------------------------------------------
TARGET_COL = "loan_status"
GRADE_MAP = {g: i for i, g in enumerate("ABCDEFG")}
BINARY_MAP = {"N": 0, "Y": 1}
ONEHOT_COLS = ["person_home_ownership", "loan_intent"]
IMPUTE_COLS = ["loan_int_rate", "person_emp_length"]
SCALE_COLS = [
    "person_age", "person_income", "person_emp_length", "loan_amnt",
    "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length",
]
MAX_AGE = 100
MAX_EMP_LENGTH = 60
TEST_SIZE = 0.2
RANDOM_STATE = 42


# --------------------------------------------------------------------------
# Fungsi-fungsi tahapan preprocessing
# --------------------------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """Memuat dataset mentah dari file CSV."""
    df = pd.read_csv(path)
    print(f"[load] Dataset dimuat: {df.shape[0]} baris, {df.shape[1]} kolom")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Menghapus baris duplikat."""
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[dedup] {before - len(df)} baris duplikat dihapus")
    return df


def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Membuang outlier tidak masuk akal pada umur & lama bekerja."""
    before = len(df)
    df = df[df["person_age"] <= MAX_AGE]
    df = df[df["person_emp_length"] <= MAX_EMP_LENGTH]
    df = df.reset_index(drop=True)
    print(f"[outlier] {before - len(df)} baris outlier dihapus")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encoding fitur kategorikal: ordinal, binary, dan one-hot."""
    df = df.copy()
    df["loan_grade"] = df["loan_grade"].map(GRADE_MAP)
    df["cb_person_default_on_file"] = df["cb_person_default_on_file"].map(BINARY_MAP)
    df = pd.get_dummies(df, columns=ONEHOT_COLS, drop_first=True, dtype=int)
    print(f"[encode] Encoding selesai, total {df.shape[1]} kolom")
    return df


def split_data(df: pd.DataFrame):
    """Memisahkan fitur/target lalu melakukan stratified train-test split."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"[split] Latih: {X_train.shape} | Uji: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def impute_missing(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Imputasi missing value memakai median data latih (anti data leakage)."""
    medians = X_train[IMPUTE_COLS].median()
    X_train[IMPUTE_COLS] = X_train[IMPUTE_COLS].fillna(medians)
    X_test[IMPUTE_COLS] = X_test[IMPUTE_COLS].fillna(medians)
    print(f"[impute] Missing value diisi dengan median data latih")
    return X_train, X_test


def scale_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Standarisasi fitur numerik, scaler di-fit pada data latih saja."""
    scaler = StandardScaler()
    X_train[SCALE_COLS] = scaler.fit_transform(X_train[SCALE_COLS])
    X_test[SCALE_COLS] = scaler.transform(X_test[SCALE_COLS])
    print(f"[scale] Standarisasi {len(SCALE_COLS)} fitur numerik selesai")
    return X_train, X_test


# --------------------------------------------------------------------------
# Fungsi utama: menjalankan seluruh pipeline preprocessing
# --------------------------------------------------------------------------
def preprocess_data(input_path: str, output_dir: str | None = None):
    """
    Menjalankan seluruh pipeline preprocessing dan mengembalikan data
    yang siap dilatih.

    Parameters
    ----------
    input_path : str
        Path file CSV dataset mentah.
    output_dir : str, optional
        Jika diisi, train.csv & test.csv hasil preprocessing disimpan ke folder ini.

    Returns
    -------
    X_train, X_test, y_train, y_test : pandas objects siap dilatih.
    """
    df = load_data(input_path)
    df = remove_duplicates(df)
    df = handle_outliers(df)
    df = encode_features(df)

    X_train, X_test, y_train, y_test = split_data(df)
    X_train, X_test = impute_missing(X_train, X_test)
    X_train, X_test = scale_features(X_train, X_test)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        train_out = X_train.copy()
        train_out[TARGET_COL] = y_train.values
        test_out = X_test.copy()
        test_out[TARGET_COL] = y_test.values
        train_out.to_csv(os.path.join(output_dir, "train.csv"), index=False)
        test_out.to_csv(os.path.join(output_dir, "test.csv"), index=False)
        print(f"[save] Dataset preprocessing disimpan ke '{output_dir}/'")

    print("[done] Preprocessing selesai — data siap dilatih.")
    return X_train, X_test, y_train, y_test


def main():
    parser = argparse.ArgumentParser(
        description="Otomatisasi preprocessing dataset Credit Scoring."
    )
    parser.add_argument(
        "--input", default="credit_scoring_raw.csv",
        help="Path dataset mentah (default: credit_scoring_raw.csv)",
    )
    parser.add_argument(
        "--output", default="preprocessing/credit_scoring_preprocessing",
        help="Folder output dataset hasil preprocessing",
    )
    args = parser.parse_args()
    preprocess_data(args.input, args.output)


if __name__ == "__main__":
    main()
