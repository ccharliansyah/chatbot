## Background
Jaya Jaya Institut merupakan salah satu institusi pendidikan perguruan yang telah berdiri sejak tahun 2000. Hingga saat ini ia telah mencetak banyak lulusan dengan reputasi yang sangat baik. Akan tetapi, terdapat banyak juga siswa yang tidak menyelesaikan pendidikannya alias dropout.

Jumlah dropout yang tinggi ini tentunya menjadi salah satu masalah yang besar untuk sebuah institusi pendidikan. Oleh karena itu, Jaya Jaya Institut ingin mendeteksi secepat mungkin siswa yang mungkin akan melakukan dropout sehingga dapat diberi bimbingan khusus.

Nah, sebagai calon data scientist masa depan Anda diminta untuk membantu Jaya Jaya Institut dalam menyelesaikan permasalahannya. Mereka telah menyediakan dataset. Selain itu, mereka juga meminta Anda untuk membuatkan dashboard agar mereka mudah dalam memahami data dan memonitor performa siswa. 


## Kriteria

Terdapat 5 kriteria utama yang harus Anda penuhi dalam mengerjakan proyek submission pertama ini.

# Kriteria 1: Menggunakan Templat Proyek yang Telah Disediakan
Pada submission ini, Anda harus menjalankan proyek data science menggunakan templat :

```
Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech
Business Understanding
Jelaskan latar belakang bisnis dari perushaan tersebut.

Permasalahan Bisnis
Tuliskan seluruh permasalahan bisnis yang akan diselesaikan.

Cakupan Proyek
Tuliskan cakupan proyek yang akan dikerjakan.

Persiapan
Sumber data: ....

Setup environment:


Business Dashboard
Jelaskan tentang business dashboard yang telah dibuat. Jika ada, sertakan juga link untuk mengakses dashboard tersebut.

Menjalankan Sistem Machine Learning
Jelaskan cara menjalankan protoype sistem machine learning yang telah dibuat. Selain itu, sertakan juga link untuk mengakses prototype tersebut.


Conclusion
Jelaskan konklusi dari proyek yang dikerjakan.

Rekomendasi Action Items
Berikan beberapa rekomendasi action items yang harus dilakukan perusahaan guna menyelesaikan permasalahan atau mencapai target mereka.

action item 1
action item 2
```

# Kriteria 2: Menjalankan Seluruh Proses dalam Proyek Data Science
Mirip seperti berbagai studi kasus sebelumnya, Anda harus melakukan seluruh proses dalam proyek data science mulai dari business understanding sampai deployment (dapat dijalankan pada Streamlit Community Cloud). Semua tahapan tersebut harus terdokumentasi dengan rapi sesuai dengan template proyek yang telah disediakan. Selain itu, pastikan untuk menyertakan kesimpulan atau conclusion pada berkas Markdown (.md) sebagai jawaban dari permasalahan yang dihadapi oleh Jaya Jaya Institut.
template nya : 
```
Proyek Akhir: Menyelesaikan Permasalahan Perusahaan Edutech
Nama:
Email:
Id Dicoding:
Persiapan
Menyiapkan library yang dibutuhkan


     
Menyiapkan data yang akan diguankan
Data Understanding


     
Data Preparation / Preprocessing


     
Modeling


     
Evaluation
```

# Kriteria 3: Membuat Minimal Satu Dashboard
Pada proyek ini Anda diminta untuk membuat minimal satu dashboard untuk membantu Jaya Jaya Institut dalam memahami data dan memonitor performa siswa. Pada prosesnya, Anda dapat menggunakan metabase sebagai tool utama. Pastikan untuk menyertakan email dan password pada berkas Markdown (.md). Sebagai alternatif, Anda dapat menggunakan email “root@mail.com” dan password “root123”. Setelah selesai membuat dashboard, Anda perlu mengekspor dashboard beserta database instance dari container metabase. Hal ini dapat Anda lakukan dengan menjalankan perintah berikut (perintah di bawah ini mengasumsi nama container yang Anda buat adalah metabase).

docker cp metabase:/metabase.db/metabase.db.mv.db ./

# Kriteria 4: Membuat Minimal Satu Solusi Machine Learning yang Siap Digunakan
Selain membuat dashboard, Anda juga diminta untuk mengembangkan solusi machine learning yang siap digunakan oleh user dalam bentuk prototype yang dibuat menggunakan streamlit. Jangan lupa menyematkan tahapan untuk menjalankan prototype tersebut. 

Selain itu, pastikan Anda juga telah berhasil menghubungkan prototype tersebut dengan Streamlit Community Cloud sehingga ia dapat dijalankan pada environment cloud dan diakses secara remote. Kemudian sertakan link untuk mengakses prototype tersebut pada dokumen Markdown (.md).

# Kriteria 5: Merekomendasikan Action Items
Berdasarkan hasil dalam proyek data science yang telah Anda kerjakan, berikan beberapa rekomendasi action items yang dapat diikuti oleh perusahaan untuk mencapai target mereka. Action items tersebut dapat Anda tuliskan dalam dokumen Markdown (.md).




## Penilaian
1. Memberikan dokumentasi menggunakan text cell pada notebook (.ipynb) untuk menjelaskan setiap tahapan dalam proyek data science. 
2. Membuat visualisasi data yang baik dan efektif dengan menerapkan prinsip desain dan integritas.


## Submission
Berikut merupakan beberapa poin yang perlu diperhatikan ketika mengirimkan submission.

1. Berkas Jupyter Notebook atau Colab Notebook (.ipynb). Pastikan berkas notebook tersebut sudah dijalankan.
2. Berkas Python (.py) yang digunakan untuk menjalankan prototype sistem machine learning.
3. Berkas requirements.txt yang berisi berbagai library yang digunakan dalam proses analisis data. Berikut contoh berkas requirements yang digunakan pada proyek latihan: contoh_requirements.txt.
4. Berkas Markdown (.md) yang berisi dokumentasi proyek, action items, dan cara menjalankan sistem machine learning yang dibuat.
5. Screenshot dashboard yang telah dibuat: username_dicoding-dashboard.
6. Menyertakan seluruh kebutuhan (dependencies) untuk menjalankan proyek data science seperti model, module, Dockerfile, dll.
7. Berkas metabase.db.mv.db (jika membuat dashboard dengan metabase).
8. Jika Anda menerapkan saran kedua, pastikan Anda memberikan penjelasan singkat mengenai tahapan analisis yang dilakukan dan insight dari output analisis tersebut.


# Format Berkas 
Format Berkas Submission
Folder Final berisi beberapa berkas seperti berikut.

1. Berkas Jupyter Notebook atau Colab Notebook (.ipynb).
2. Berkas requirements.txt.
3. Berkas Markdown (.md).
4. Berkas metabase.db.mv.db (jika membuat dashboard dengan metabase).
5. Berkas Python (.py).
6. Berkas model machine learning.
7. Screenshot dashboard: username_dicoding-dashboard.