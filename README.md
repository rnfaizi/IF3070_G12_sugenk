# IF3070_G12_sugenk

Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial 2026/2027 — **Supervised Learning**
Kelompok 12 (**sugenk**)

Repository ini berisi implementasi *from scratch* algoritma *supervised learning* beserta perbandingannya dengan scikit-learn untuk dua kasus:

- **Klasifikasi situs phishing**: Decision Tree Learning (C4.5), Logistic Regression (L1, L2, Elastic Net), dan Naive Bayes
- **Regresi rating pemain sepak bola**: Linear Regression (gradient descent, normal equation, L1, L2)

## Ringkasan hasil

Validasi memakai *stratified* 5-fold (klasifikasi) dan 5-fold (regresi) dengan `SEED = 42`.

| Kasus | Model *from scratch* | Metrik CV |
| --- | --- | --- |
| Klasifikasi | **Logistic Regression (L2, Adam) + fitur tambahan** (submisi final) | ROC AUC 0,9905 ± 0,0012 |
| Klasifikasi | Logistic Regression (L1) | ROC AUC 0,9829 ± 0,0030 |
| Klasifikasi | DTL C4.5 + *pessimistic pruning* | ROC AUC 0,9709 ± 0,0052 |
| Klasifikasi | Naive Bayes (kategorikal + Gaussian) | ROC AUC 0,9214 ± 0,0060 |
| Regresi | Linear Regression (L2, normal equation) | RMSE 0,3861 ± 0,0044 |

## Struktur repository

```
src/
  models/                      implementasi from scratch (hanya NumPy, tanpa scikit-learn)
    base.py                    interface bersama: fit, predict, predict_proba, save, load, get_params
    dtl_c45.py, c45_split.py   Decision Tree Learning C4.5
    logreg.py                  Logistic Regression
    naive_bayes.py             Naive Bayes
    linreg.py                  Linear Regression
    softmax_reg.py             softmax regression untuk imputasi posisi pemain (regresi)
  preprocessing/
    pipeline_cls.py            pipeline klasifikasi (fit di train, transform di train/test)
    pipeline_reg.py            pipeline regresi
    fitur_logreg.py            fitur tambahan Logistic Regression (binning, interaksi, pangkat, frequency/target encoding)
  utils/metrics.py             metrik regresi (MAE, RMSE, R²)
  utils/visualisasi_tree.py    gambar percabangan pohon C4.5 top-N
  utils/visualisasi_nb.py      graf Naive Bayes
  config.py                    SEED dan path
  eda_klasifikasi.ipynb        EDA dataset phishing
  eda_regresi.ipynb            EDA dataset rating pemain
  notebook.ipynb               NOTEBOOK UTAMA: seluruh alur sesuai template asisten (klasifikasi + regresi)
  notebook_dtl.ipynb           tuning, perbandingan scikit-learn, dan submisi DTL
  notebook_logreg.ipynb        tuning, perbandingan scikit-learn, fitur tambahan, bonus Adam dan video kontur log-loss, serta submisi Logistic Regression
  notebook_nb.ipynb            evaluasi, perbandingan scikit-learn, peningkatan (binning dan seleksi fitur), dan submisi Naive Bayes
  notebook_cost_sensitive.ipynb  bonus cost-sensitive classification
  notebook_bonus_nb.ipynb      bonus graf Naive Bayes
  notebook_bonus_tree.ipynb    bonus visualisasi percabangan tree top-N
  notebook_regresi.ipynb       pipeline, tuning, perbandingan scikit-learn, dan submisi regresi
tests/                         tes Linear Regression dan pipeline regresi
data/                          dataset Kaggle (tidak di-commit)
docs/                          laporan (.pdf)
output/
  models/                      model klasifikasi tersimpan + ringkasan (.json)
  submission/                  file submisi Kaggle klasifikasi
  figures/                     gambar dan tabel perbandingan klasifikasi
  regresi/                     model, submisi, dan gambar regresi
```

## Setup

Diuji dengan **Python 3.14** (versi library di `requirements.txt`).

```bash
git clone https://github.com/rnfaizi/IF3070_G12_sugenk.git
cd IF3070_G12_sugenk
python -m venv .venv
```

Aktifkan virtual environment:

| Sistem | Perintah |
| --- | --- |
| Windows (PowerShell) | `.\.venv\Scripts\Activate.ps1` |
| Windows (Command Prompt) | `.venv\Scripts\activate.bat` |
| Linux / macOS | `source .venv/bin/activate` |

Lalu pasang dependensi:

```bash
python -m pip install -r requirements.txt
```

Catatan Windows:
- Jika PowerShell menolak menjalankan skrip, jalankan sekali `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- Pastikan `python --version` menunjukkan Python Windows resmi, bukan Python bawaan MSYS2/Git Bash. Jika ragu, buat venv dengan `py -3.14 -m venv .venv`.

## Dataset

Unduh dataset dari Kaggle dan letakkan seperti berikut:

```
data/
  phising/   train.csv, test.csv, sample_submission.csv   (klasifikasi)
  rating/    train.csv, test.csv, sample_submission.csv   (regresi)
```

- Klasifikasi: https://www.kaggle.com/t/c3826d3b82944c7f9d54f2effbe5a8de
- Regresi: https://www.kaggle.com/t/873ab2297df6486b9ed2fa40d7c8f293

## Cara menjalankan

Buka notebook di folder `src/` (kernel: `.venv`), lalu jalankan **Restart & Run All**.

**Notebook utama adalah `src/notebook.ipynb`** (sekitar 2 menit). Notebook ini menjalankan seluruh alur dan menghasilkan semua model serta file submisi. Notebook lain adalah notebook pendamping berisi tuning lengkap, bonus, dan analisis tambahan; masing-masing berdiri sendiri dan bisa dijalankan dalam urutan apa pun.

| Notebook | Keluaran |
| --- | --- |
| `notebook.ipynb` | `output/models/{logreg_fe,logreg,dtl,nb}.pkl`, `output/submission/submission_{logreg_fe,logreg,dtl,nb}.csv`, `output/regresi/models/final/`, `output/regresi/submission_regresi.csv` |
| `notebook_dtl.ipynb` | `output/models/dtl.pkl`, `output/submission/submission_dtl.csv` |
| `notebook_logreg.ipynb` | `output/models/logreg{,_fe}.pkl`, `output/submission/submission_logreg{,_fe}.csv`, `output/figures/logreg_kontur_loss.mp4` |
| `notebook_nb.ipynb` | `output/models/nb{,_v2,_v3,_v4}.pkl`, `output/submission/submission_nb{,_v2,_v3,_v4}.csv`, `output/figures/nb_roc_dan_probabilitas.png`, `output/figures/nb_confusion_matrix.png` |
| `notebook_cost_sensitive.ipynb` | `output/figures/cost_sensitive_*.png` |
| `notebook_bonus_tree.ipynb` | `output/figures/dtl_pohon_*.png` |
| `notebook_bonus_nb.ipynb` | `output/figures/nb_graf_v4.png`, `output/figures/nb_graf_informasi_mutual.csv` |
| `notebook_regresi.ipynb` | `output/regresi/models/final/`, `output/regresi/submission_regresi.csv` |

**Submisi final Kaggle:**
- Klasifikasi: `output/submission/submission_logreg_fe.csv` (Logistic Regression L2 + fitur tambahan), *checksum* (jumlah kolom `target`) 1701.978101
- Regresi: `output/regresi/submission_regresi.csv` (Linear Regression L2), *checksum* 363581.363765

`notebook.ipynb` mencetak *checksum* yang sama setelah *run* ulang. Hash file bisa berbeda antar-mesin (digit terakhir *float* dan akhir baris), walaupun nilainya identik.

Menjalankan tes regresi (dari folder utama repository):

```bash
python tests/test_linreg.py
python tests/test_softmax_pipeline.py
```

## Laporan

Laporan lengkap ada di `docs/`.

## Pembagian tugas

| NIM | Nama | Tanggung jawab |
| --- | --- | --- |
| 18224008 | Reza Nashwan Faizi | EDA dan pipeline preprocessing klasifikasi; DTL C4.5: split numerik, penanganan nilai hilang, *pessimistic pruning*; notebook final; pengelolaan repository; bonus *cost-sensitive classification* |
| 18224050 | Syafaq Jiwa Raharjo | DTL C4.5: struktur pohon, *gain ratio*, split kategorikal, prediksi, tuning, dan perbandingan scikit-learn; bonus visualisasi percabangan tree top-N |
| 18224086 | Faiz Muhammad Sauqi | Logistic Regression dengan regularisasi L1, L2, dan Elastic Net; tuning dan perbandingan scikit-learn; fitur tambahan; bonus optimizer Adam dan video kontur log-loss |
| 18224043 | Aldyto Rafif Abhinaya | Naive Bayes; peningkatan Naive Bayes; pemilihan model dan submisi Kaggle klasifikasi; bonus graf Naive Bayes |
| 18224084 | Muhammad Ghiffary Alfathan | EDA, pipeline, dan Linear Regression untuk regresi; submisi Kaggle regresi; kompilasi laporan |
