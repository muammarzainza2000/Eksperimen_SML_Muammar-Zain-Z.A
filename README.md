# Eksperimen SML — Credit Scoring

Repository ini berisi tahap **eksperimen & otomatisasi data preprocessing**
untuk submission kelas *Membangun Sistem Machine Learning* (Kriteria 1).

## Studi Kasus

Credit Scoring / Credit Risk — memprediksi apakah seorang peminjam akan
mengalami *default* (gagal bayar). Dataset bersifat tabular dengan target
biner `loan_status` (0 = lancar, 1 = default).

## Struktur Folder

```
Eksperimen_SML_NamaSiswa/
├── .github/
│   └── workflows/
│       └── preprocessing.yml          # Workflow GitHub Actions (otomatisasi)
├── credit_scoring_raw.csv             # Dataset mentah
├── preprocessing/
│   ├── automate_NamaSiswa.py          # Script otomatisasi preprocessing
│   └── credit_scoring_preprocessing/  # Output: dataset siap dilatih
│       ├── train.csv
│       └── test.csv
├── Eksperimen_NamaSiswa.ipynb         # Notebook eksperimen (Loading, EDA, Preprocessing)
├── requirements.txt
└── README.md
```

## Cara Menjalankan

### 1. Notebook eksperimen
```bash
pip install -r requirements.txt
jupyter notebook Eksperimen_NamaSiswa.ipynb
```

### 2. Otomatisasi preprocessing
```bash
python preprocessing/automate_NamaSiswa.py \
    --input credit_scoring_raw.csv \
    --output preprocessing/credit_scoring_preprocessing
```

### 3. GitHub Actions
Workflow `preprocessing.yml` berjalan otomatis setiap ada `push` ke branch
`main` (atau dijalankan manual). Hasilnya berupa dataset preprocessing
terbaru yang di-*commit* kembali ke repo dan tersedia sebagai *artifact*.

## Tahapan Preprocessing

1. Menghapus baris duplikat
2. Menangani outlier tidak masuk akal (umur & lama bekerja)
3. Encoding fitur kategorikal (ordinal, binary, one-hot)
4. Train-test split (stratified 80:20)
5. Imputasi missing value dengan median data latih
6. Standarisasi fitur numerik (`StandardScaler`)
