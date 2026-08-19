# Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech

## Business Understanding

Jaya Jaya Institut telah beroperasi sejak tahun 2000 dan menghadapi tingkat mahasiswa yang tidak menyelesaikan pendidikan cukup tinggi. Institusi memerlukan cara untuk memahami pola dropout dan mendeteksi mahasiswa yang membutuhkan bantuan sedini mungkin. Proyek ini menyediakan business dashboard dan prototype machine learning sebagai alat triase bagi konselor.

### Permasalahan Bisnis

1. Seberapa besar dropout dan kelompok mahasiswa mana yang paling berisiko?
2. Apakah informasi pendaftaran serta progres semester pertama dapat digunakan untuk memberi peringatan dini?
3. Bagaimana hasil analisis dapat disajikan sebagai prioritas intervensi yang mudah digunakan dan tetap melibatkan penilaian manusia?

### Cakupan Proyek

- Validasi dan eksplorasi 4.424 data mahasiswa.
- EDA status, program studi, kelompok usia, kondisi finansial, dan progres semester pertama.
- Klasifikasi biner `Dropout` vs `Non-dropout` menggunakan Logistic Regression dan Random Forest.
- Pemilihan threshold pada validation set serta evaluasi final pada test set terpisah.
- Business dashboard dengan delapan kartu KPI/visualisasi di Metabase.
- Prototype prediksi machine learning dalam aplikasi Streamlit.
- Ekspor model, metadata, SQLite sumber, dan application database H2 Metabase.

## Persiapan

Sumber data utama: [Dicoding Academy - Students' Performance](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance), berkas `data.csv`.

`notebook.ipynb` siap dijalankan melalui **Runtime > Run all** di Google Colab dan mengunduh dataset langsung dari URL raw GitHub Dicoding. Upload CSV atau mounting Google Drive tidak diperlukan.

Setup environment (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train
python scripts\build_notebook.py
```

## Business Dashboard

Dashboard dibuat menggunakan **Metabase v0.63.13**. Dashboard ID 2 berisi:

- KPI jumlah mahasiswa, dropout rate, graduation rate, dan approval semester pertama;
- komposisi status mahasiswa;
- sepuluh program studi dengan dropout tertinggi;
- dropout menurut risiko finansial;
- approval semester pertama menurut status.

Seluruh delapan kartu telah dijalankan dan diverifikasi terhadap 4.424 baris pada tabel `student_performance`.
source : https://github.com/dicodingacademy/dicoding_dataset/blob/main/students_performance/data.csv

Kredensial instance lokal:

- Email: `root@mail.com`
- Password: tentukan melalui environment variable `METABASE_PASSWORD` atau argumen `--password` ketika menjalankan `scripts/setup_metabase.py`.

Konfigurasi Compose hanya bind ke `127.0.0.1`. Jangan menyimpan password di Git atau membuka instance ke jaringan publik tanpa menerapkan kontrol akses yang sesuai.

Jalankan instance yang sudah berisi dashboard:

```powershell
docker compose up metabase
```

Kemudian buka `http://localhost:3000/dashboard/2` dan login menggunakan kredensial yang dikonfigurasi. Path SQLite di dalam Metabase dibuat relatif (`student_dashboard.db`) dan volume Compose memasangnya ke `/app`.

Apabila perlu menyalin ulang H2 dari container sesuai format submission:

```powershell
docker cp metabase:/metabase.db/metabase.db.mv.db ./
```

## Menjalankan Sistem Machine Learning

1. Pasang dependensi dengan `python -m pip install -r requirements.txt`.
2. Artefak model siap pakai tersedia di `model/dropout_model.joblib`. Untuk melatih ulang, jalankan `python -m src.train`.
3. Jalankan aplikasi lokal dengan `streamlit run streamlit_app.py`.
4. Isi profil mahasiswa lalu tekan **Hitung risiko dropout** untuk memperoleh probabilitas, tingkat risiko, dan saran tindak lanjut.

Aplikasi machine learning juga dapat diakses secara publik melalui [Streamlit Community Cloud](https://chatbot-lze9j39hew.streamlit.app/).

Streamlit hanya digunakan untuk prototype machine learning, bukan business dashboard. Business dashboard tetap tersedia melalui Metabase.

### Hasil Evaluasi

Data dibagi secara stratified menjadi train 70% (3.096), validation 15% (664), dan test 15% (664). Random Forest terpilih menggunakan threshold 0,41.

| Metrik | Nilai |
|---|---:|
| Accuracy | 83,6% |
| Precision dropout | 71,0% |
| Recall dropout | 82,6% |
| F1 dropout | 76,4% |
| ROC-AUC | 0,899 |

Dari 213 mahasiswa dropout pada test set, model menemukan 176 dan melewatkan 37. Model juga menghasilkan 72 false positive. Hasil harus dipakai untuk memprioritaskan bantuan, bukan menghukum atau membatasi layanan.

## Conclusion

Dropout mencakup 32,1% data. Mahasiswa dengan tunggakan atau biaya pendidikan belum lunas memiliki dropout 70,6%, dibandingkan 23,8% pada kelompok finansial stabil. Mahasiswa dengan approval mata kuliah semester pertama di bawah 50% memiliki dropout 77,4%. Program dengan dropout tertinggi mencakup Equinculture (55,3%), Informatics Engineering (54,1%), dan Management kelas malam (50,7%).

EDA kelompok usia juga menunjukkan peningkatan dropout pada mahasiswa yang masuk pada usia lebih dewasa. Temuan ini digunakan untuk menyesuaikan bentuk dukungan, bukan sebagai dasar diskriminasi.

## Rekomendasi Action Items

1. Hubungi mahasiswa berisiko tinggi maksimal dua hari kerja setelah skor diperbarui dan lakukan asesmen akademik-finansial.
2. Tawarkan skema pembayaran, konseling finansial, dan jalur beasiswa bagi mahasiswa dengan tunggakan atau biaya belum lunas.
3. Aktifkan tutoring terarah ketika approval semester pertama di bawah 50% atau terdapat mata kuliah tanpa evaluasi.
4. Prioritaskan program studi dengan dropout tinggi untuk audit beban studi, jadwal, dan dukungan pengajaran.
5. Pantau recall, precision, calibration, dan perbedaan performa antarkelompok setiap semester.
