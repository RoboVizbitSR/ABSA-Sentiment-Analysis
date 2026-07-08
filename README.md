# Analisis Sentimen Berbasis Aspek — Twitter US Airline

Analisis sentimen berbasis aspek (_Aspect-Based Sentiment Analysis_ atau **ABSA**) pada dataset **Twitter US Airline Sentiment**, mengikuti penelitian Marutho et al. (2024) — _Optimizing ABSA using sentence embedding transformer, Bayesian search clustering, and sparse attention_ (`reference.pdf`).

Alur kerja sistem adalah: membersihkan dan melakukan lemmatisasi tweet → menghasilkan _sentence embedding_ menggunakan **SBERT** → melakukan **clustering dengan Bayesian search + IDF** untuk membentuk label aspek karena tweet tidak memiliki anotasi aspek → menggunakan classifier **sparse attention berbasis sparsemax** yang dilatih secara _end-to-end_ untuk memprediksi sentimen terhadap setiap aspek.

Aplikasi Streamlit digunakan untuk menyediakan antarmuka terhadap model yang telah dilatih. Sebagai pembanding, tersedia pula model baseline berbasis TF-IDF, yaitu Logistic Regression, Naive Bayes, SVM, serta KNN + Naive Bayes.

## 1. Instalasi

Membutuhkan Python 3.10 atau versi yang lebih baru. GPU CUDA bersifat opsional, tetapi dapat mempercepat proses pelatihan SBERT.

```bash
# jalankan dari direktori utama proyek
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Catatan:

- Corpus NLTK yang digunakan untuk proses lemmatisasi, seperti WordNet, POS Tagger, dan Punkt, akan diunduh secara otomatis ketika program pertama kali dijalankan. Tidak diperlukan proses instalasi manual.
    
- `scikit-optimize` bersifat opsional. Apabila library tersebut tersedia, proses clustering akan menggunakan Bayesian search seperti yang digunakan pada penelitian acuan. Jika tidak tersedia, sistem akan menggunakan metode _k-scan_ dengan hasil yang sama, tetapi sedikit lebih lambat.
    

## 2. Struktur Folder dan File

```text
ABSA-Sentiment-Analysis/
├── app/                              # aplikasi Streamlit
│   ├── app.py                        #   halaman utama / panduan (entry point)
│   ├── absa_app.py                   #   fungsi bersama: memuat model + preprocessing + prediksi
│   └── pages/
│       ├── 1_Input.py                #   memasukkan tweet dan aspek
│       ├── 2_Result_Analysis.py      #   tabel dan grafik sentimen setiap aspek
│       └── 3_Evaluation_Dashboard.py #   metrik evaluasi data pengujian
├── src/                              # modul Python yang dapat digunakan kembali
│   ├── utils.py                      #   path, konfigurasi, dan class model sparse attention
│   ├── preprocessing.py              #   clean_tweet + lemmatize + load_data
│   ├── train.py                      #   melatih model SBERT → python src/train.py
│   └── predict.py                    #   inferensi → python src/predict.py
├── notebooks/                        # versi interaktif
│   ├── absa_notebook_twitter.ipynb           # SBERT + sparse attention (pelatihan)
│   ├── absa_predict_twitter.ipynb            # inferensi + heatmap kemiripan semantik
│   ├── absa_notebook_tfidf_twitter.ipynb     # baseline TF-IDF (LogReg / NB / SVM)
│   └── absa_notebook_tfidf_knn_nb_twitter.ipynb  # TF-IDF dengan KNN & Naive Bayes
├── data/                             # Tweets.csv, database.sqlite
├── models/                           # model tersimpan yang dihasilkan dari proses pelatihan
├── reports/                          # metrik hasil ekspor: twitter/, twitter_sbert/, twitter_knn_nb/
├── reference.pdf                     # artikel ilmiah yang direimplementasikan
├── requirements.txt
└── README.md
```

Path yang digunakan di dalam direktori `src/` dan `app/` ditentukan secara relatif terhadap direktori utama proyek melalui lokasi masing-masing file. Oleh karena itu, script dapat dijalankan dari direktori mana pun.

Notebook berada di dalam direktori `notebooks/` dan menggunakan path `../data`, `../models`, serta `../reports`. Jalankan notebook dengan direktori `notebooks/` sebagai _working directory_. Pengaturan ini umumnya menjadi konfigurasi default pada Jupyter.

## 3. Cara Melatih Model

Untuk melatih model SBERT secara _end-to-end_, mulai dari proses memuat data → clustering untuk membentuk aspek → fine-tuning → evaluasi → ekspor hasil, jalankan:

```bash
python src/train.py
```

Proses tersebut akan menghasilkan:

- `models/absa_model_sbert_twitter.pt` — model yang telah dilatih dengan ukuran sekitar 90 MB.
    
- `reports/twitter_sbert/` — berisi _classification report_, _confusion matrix_, `metrics.csv`, dan hasil analisis kesalahan.
    

Proses pelatihan menggunakan seluruh dataset yang berjumlah sekitar 14.640 tweet dengan nilai `EPOCHS = 4`.

Sistem menggunakan mekanisme _early stopping_ berdasarkan nilai macro-F1 pada data validasi. Proses pelatihan membutuhkan waktu beberapa menit apabila menggunakan GPU dan akan berjalan lebih lambat apabila menggunakan CPU.

Parameter pelatihan dapat disesuaikan melalui file `src/utils.py`, seperti:

- `EPOCHS`
    
- `BATCH`
    
- _learning rate_
    

Apabila lebih memilih versi interaktif atau ingin menggunakan model baseline TF-IDF, jalankan notebook yang sesuai pada direktori `notebooks/`:

- `absa_notebook_twitter.ipynb` — pipeline SBERT yang sama, disertai visualisasi dan tampilan _aspect attention_.
    
- `absa_notebook_tfidf_twitter.ipynb` — TF-IDF dengan Logistic Regression, Naive Bayes, dan SVM.
    
- `absa_notebook_tfidf_knn_nb_twitter.ipynb` — TF-IDF dengan KNN dan Naive Bayes.
    

## 4. Cara Menjalankan Aplikasi

Lakukan pelatihan model terlebih dahulu sehingga file `models/absa_model_sbert_twitter.pt` tersedia.

Kemudian, dari direktori utama proyek, jalankan:

```bash
streamlit run app/app.py
```

Setelah aplikasi berjalan, buka aplikasi melalui browser.

Fitur yang tersedia meliputi:

- **📝 Input** — memasukkan atau menempelkan tweet dan mengubah daftar aspek. Daftar aspek awal menggunakan daftar aspek terkait layanan maskapai penerbangan.
    
- **📊 Analisis Hasil** — menampilkan sentimen dan tingkat keyakinan untuk setiap aspek dalam bentuk tabel dan grafik.
    
- **📈 Dashboard Evaluasi** — menampilkan accuracy, macro-F1, dan confusion matrix yang diperoleh dari `reports/twitter_sbert/`.
    

## 5. Contoh Penggunaan

### Melalui Aplikasi

Masukkan tweet berikut:

```text
Flight delayed 3 hours and the staff were rude, but the refund was quick
```

Gunakan aspek:

```text
delay
staff
refund
```

Sistem akan menghasilkan prediksi sentimen untuk setiap aspek sebagai berikut:

|aspek|sentimen|confidence|
|---|---|---|
|delay|negative|0.93|
|staff|negative|0.88|
|refund|positive|0.81|

### Melalui Python atau Script

Model yang sama juga dapat digunakan melalui `src/predict.py`:

```python
import sys
sys.path.insert(0, "src")

from predict import predict_aspect, predict_aspects

predict_aspect(
    "You lost my bag and no one will answer the phone.",
    "baggage"
)

# -> ('negative', 0.94)

predict_aspects(
    "Cheap fares but the website is a mess.",
    ["booking", "price"]
)

# -> [
#     {
#         'aspect': 'booking',
#         'sentiment': 'negative',
#         'confidence': 0.79
#     },
#     {
#         'aspect': 'price',
#         'sentiment': 'positive',
#         'confidence': 0.72
#     }
# ]
```

Demo bawaan juga dapat dijalankan secara langsung dengan perintah:

```bash
python src/predict.py
```
