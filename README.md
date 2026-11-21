# IF3070_G12_sugenk

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027 — **Supervised Learning**.
Kelompok 12 (**sugenk**).

Repository ini berisi implementasi *from scratch* algoritma supervised learning (DTL C4.5, Logistic Regression, Naive Bayes, Linear Regression) beserta perbandingannya dengan scikit-learn, untuk dua kasus:

- **Klasifikasi** situs phishing
- **Regresi** rating pemain sepak bola

## Struktur

```
src/
  models/          implementasi from scratch (tanpa scikit-learn)
  preprocessing/   pipeline cleaning & transformasi
  utils/           metrik, cross-validation, IO
  config.py        seed dan path
  notebook.ipynb   notebook pengerjaan
data/              dataset Kaggle (tidak di-commit)
docs/              laporan (.pdf)
output/            hasil run: submisi, model tersimpan, gambar
```

## Setup

Membutuhkan Python 3.10 atau lebih baru.

```bash
git clone https://github.com/rnfaizi/IF3070_G12_sugenk.git
cd IF3070_G12_sugenk
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Unduh dataset dari Kaggle dan letakkan di folder `data/`:

- Klasifikasi: https://www.kaggle.com/t/c3826d3b82944c7f9d54f2effbe5a8de
- Regresi: https://www.kaggle.com/t/873ab2297df6486b9ed2fa40d7c8f293

## Cara menjalankan

Buka `src/notebook.ipynb`, lalu jalankan **Restart & Run All**. Hasilnya tersimpan di `output/`.

## Pembagian tugas

| NIM | Nama | Tanggung jawab |
| --- | --- | --- |
| 18224008 | Reza Nashwan Faizi | EDA & preprocessing klasifikasi, modul metrik, DTL C4.5 (threshold numerik, null, pruning), repo & release, bonus cost-sensitive |
| 18224050 | Syafaq Jiwa Raharjo | DTL C4.5 inti (gain ratio, split kategorikal, rekursi, predict), bonus gambar tree |
| 18224086 | Faiz Muhammad Sauqi | Logistic Regression + L1/L2/Elastic Net, bonus video loss & optimizer |
| 18224043 | Aldyto Rafif Abhinaya | Naive Bayes, Kaggle klasifikasi, bonus graf Naive Bayes |
| 18224084 | Muhammad Ghiffary Alfathan | Preprocessing & Linear Regression untuk regresi, Kaggle regresi, kompilasi laporan |
