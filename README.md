# Kalerose Intent Model

Model klasifikasi intent untuk chatbot Kalerose Florist.
Capstone Asah 2026, tim A26-CS004.

## 1. Masalah yang diselesaikan

Pelanggan Kalerose Florist bertanya lewat chat dengan tujuan yang berbeda-beda:
ada yang menanyakan produk, ada yang mau memesan, ada yang mengeluh, dan ada
juga yang bertanya hal di luar urusan toko. Kalau semua pesan diperlakukan sama,
chatbot bisa menjawab keluhan dengan daftar produk, atau mencoba menjawab
pertanyaan yang seharusnya ditolak.

Model ini membaca satu pesan pelanggan dan menebak intent-nya. Hasil tebakan
dipakai layanan chatbot (repo `ai-chatbot`) untuk memilih jalur: pertanyaan
produk dijawab sistem RAG, keluhan diteruskan ke admin, dan pertanyaan di luar
konteks ditolak dengan sopan.

## 2. Data dan sumbernya

Semua data adalah data sintetis. Tidak ada chat pelanggan asli yang dipakai,
karena tim belum memiliki izin dari pemilik usaha untuk data tersebut.

| File | Jumlah | Pembuat | Cara dibuat |
|---|---|---|---|
| `data/intent_dataset_300.csv` | 300 kalimat | Tim Data Science | Disusun dengan template dan bantuan AI, bukan dari chat pelanggan asli. Id 001–084 dibuat lebih dulu dan disetujui Nathan, id 085–300 mengikuti pola template. |
| `data/intent_di_luar_konteks_draft.csv` | 50 kalimat | AI Engineer, dengan bantuan AI | Draf dibuat dengan bantuan Claude, diberi label `sintetis_llm` di kolom `source` |

Dari 50 kalimat di luar konteks, 5 kalimat (id 341–345) tidak dipakai. Kelimanya
berbentuk kalimat pesanan atau tanya harga untuk barang yang tidak dijual
Kalerose, dan membuat model salah menolak pertanyaan pelanggan yang sah.
Alasannya dijelaskan di bagian analisis kesalahan.

Jumlah data yang dipakai:

| Intent | Jumlah |
|---|---|
| tanya_produk | 50 |
| tanya_layanan | 50 |
| pemesanan | 50 |
| custom_order | 50 |
| keluhan | 50 |
| lainnya | 50 |
| di_luar_konteks | 45 |
| Total | 345 |

Jumlah antarkelas sudah seimbang, sehingga tidak diperlukan penanganan khusus
untuk ketidakseimbangan kelas.

## 3. Preprocessing

Setiap kalimat dibersihkan dengan fungsi `bersihkan` sebelum masuk ke model:

1. Diubah menjadi huruf kecil dan dibuang spasi di ujungnya.
2. Tanda baca dan emoji dibuang, yang tersisa hanya huruf, angka, dan spasi.
3. Huruf yang berulang tiga kali atau lebih dijadikan satu ("makasiii" menjadi "makasi").
4. Singkatan diganti dengan kata aslinya memakai kamus berisi 19 kata
   ("yg" menjadi "yang", "brp" menjadi "berapa")

Sebagian besar kamus disusun dari kata-kata di data latih, dan entri msh ditambahkan dari pengetahuan umum.

Dua hal yang sengaja tidak dilakukan:

- Stopword tidak dibuang. Kata seperti "berapa", "ada", dan "mau" biasanya
  dianggap tidak penting, tetapi di sini justru menjadi penanda intent.
- Tidak ada stemming. Kalimatnya pendek, dan variasi ejaan sudah ditangani
  oleh fitur TF-IDF tingkat karakter.

Fungsi yang sama harus dipakai saat model digunakan di layanan chatbot. Kalau
cara membersihkan teks berbeda antara pelatihan dan pemakaian, tebakan model
menurun tanpa ada pesan error.

## 4. Pembagian data latih dan uji

Data tidak dibagi secara acak. Sebagian besar kalimat latih dibuat dari
template, sehingga pembagian acak membuat kalimat uji dan kalimat latih berasal
dari template yang sama. Model cukup menghafal kerangka kalimatnya dan skor jadi
terlalu tinggi. Sebagai pembanding, Model A dengan pembagian acak (98 kalimat uji, diulang
dengan 5 seed) mencapai macro-F1 rata-rata 0,956, dengan rentang 0,948 sampai
0,967. Dengan pembagian berdasarkan asal data, skornya 0,885. Selisih sekitar
0,07 itu kemungkinan besar bagian skor yang datang dari kemiripan template, bukan dari
kemampuan mengenali kalimat baru.

Karena itu data uji diambil dari sumber yang berbeda dengan data latih:

| Bagian | Isi | Jumlah |
|---|---|---|
| Uji | Kalimat id 001–084, ditambah 14 kalimat `di_luar_konteks` yang diambil acak dengan `random_state=42` | 98 |
| Latih | Sisanya | 247 |

Untuk model Keras, 15% data latih disisihkan sebagai data validasi dengan
pembagian berstrata. Data uji tidak dipakai selama pelatihan.

## 5. Dua konfigurasi model dan hasilnya

Kedua model memakai fitur yang sama, yaitu potongan 2–4 huruf dengan bobot
TF-IDF. Yang dibandingkan hanya bagian pengklasifikasinya.

| | Model A | Model B |
|---|---|---|
| Pengklasifikasi | Logistic Regression | Jaringan saraf: Dense 64 (ReLU), Dropout 0,3, Dense softmax |
| Library | scikit-learn | Keras |
| Pelatihan | Pengaturan bawaan, `max_iter=1000` | Adam, maksimal 100 epoch, berhenti lebih awal bila validasi tidak membaik 8 epoch |
| Macro-F1 di data uji | 0,885 | 0,685 |
| Akurasi di data uji | 0,88 | 0,69 |

F1 per intent:

| Intent | Model A | Model B |
|---|---|---|
| custom_order | 0,77 | 0,81 |
| di_luar_konteks | 0,90 | 0,33 |
| keluhan | 0,93 | 0,84 |
| lainnya | 1,00 | 0,82 |
| pemesanan | 0,90 | 0,72 |
| tanya_layanan | 0,91 | 0,67 |
| tanya_produk | 0,79 | 0,60 |

Model yang dipilih adalah model A, dengan alasan:

- Macro-F1 lebih tinggi 0,20 pada data uji dan metrik yang sama.
- Model B memiliki sekitar - Model B memiliki 187.975 parameter, sedangkan data latihnya hanya sekitar 210 kalimat. Model sebesar
  parameter, sedangkan data latihnya hanya sekitar 210 kalimat. Model sebesar
  itu cenderung menghafal data latih.
- Model A lebih ringan. Layanan chatbot tidak perlu memasang TensorFlow.

## 6. Analisis kesalahan

Model A salah menebak 12 dari 98 kalimat uji.

Kesalahan terbanyak terjadi di sekitar `custom_order`, yang tertukar dengan
`tanya_produk` dan `pemesanan`. Contohnya:

- "bisa request warna buket?" (label: tanya_produk, tebakan: custom_order)
- "mau buket mix mawar dan tulip" (label: custom_order, tebakan: tanya_produk)
- "aku mau pesan buket mawar pink" (label: pemesanan, tebakan: custom_order)

Batas antara ketiga label itu memang tidak tegas. Kalimat seperti menanyakan
apakah warna buket bisa diminta dapat dibaca sebagai pertanyaan produk maupun
permintaan custom. Ini lebih merupakan masalah aturan pelabelan daripada
masalah model.

Pada percobaan pertama, 7 pertanyaan pelanggan yang sah ditebak sebagai
`di_luar_konteks`. Penyebab utamanya adalah 5 kalimat di luar konteks yang
bentuknya seperti kalimat pesanan untuk barang lain. Setelah kelima kalimat itu
dibuang, jumlahnya turun menjadi 2, dan macro-F1 naik dari 0,846 menjadi 0,885.

## 7. Keterbatasan

- **Data kecil.** Total 345 kalimat: 247 untuk latih dan 98 untuk uji. Angka F1 dari 98 kalimat mudah bergeser kalau datanya ditambah.
- **Seluruh data buatan, bukan chat pelanggan asli.** Ke-300 kalimat dari tim Data Science disusun dengan template dan bantuan AI, ditambah kalimat `di_luar_konteks` yang sintetis. Skor 0,885 mengukur kemampuan mengenali kalimat buatan itu, dan belum tentu sama pada pesan pelanggan Kalerose yang sebenarnya. Sebagian kalimat hasil template juga tidak wajar secara bahasa.
- **Kelas `di_luar_konteks` berisi kalimat sintetis** yang dibuat dengan bantuan LLM dan belum selesai ditinjau manusia.
- **Data uji tidak sepenuhnya bersih.** Lima kalimat dikeluarkan dari kelas `di_luar_konteks` setelah kesalahan pada data uji dilihat. Angka 0,885 sudah dikonfirmasi ulang pada uji eksternal 5 Desember 2026. Hasilnya: akurasi 0,567 dan macro-F1 0,629, dibandingkan internal 0,88 dan 0,885. Uji eksternal hanya memuat 6 kelas in-scope.
- **Model B hanya dilatih dengan satu seed.** Selisih terhadap Model A cukup besar, tetapi angka persisnya bisa berubah pada seed lain.
- **`custom_order` dan `tanya_produk` masih sering tertukar** (F1 0,77 dan 0,79), karena kalimatnya memang mirip.
- **Di layanan, model tidak bekerja sendirian.** Pesan diperiksa aturan regex lebih dulu, baru diteruskan ke model. Porsi regex 19 dari 60 dan model 41 dari 60 in-scope dijawab pada uji eksternal 5 Desember 2026. Uji itu memakai kalimat buatan AI dari Tim Data Science, bukan chat pelanggan asli.
- **Nama label model berbeda dengan label di layanan**, sehingga hasil prediksi dipetakan lebih dulu sebelum dipakai.
- **Kolom `source` di dataset belum akurat.** Semua baris tertulis `manual`, padahal id 085–300 berasal dari template. Perbaikan sudah diminta ke tim Data Science dan belum masuk ke salinan di repo ini.

## 8. Cara menjalankan ulang

1. Buka `notebooks/01_intent_training.ipynb` di Google Colab.
2. Notebook membaca data dari Google Drive, di folder `/content/drive/MyDrive/capstone-intent/data/`. Unggah dua file dari folder `data/` repo ini ke folder tersebut, atau ubah path di sel pertama.
3. Jalankan semua sel secara berurutan (Runtime > Run all).
4. Notebook menghasilkan tiga file: `intent_tfidf_logreg.joblib`, `intent_keras_mlp.keras`, dan `label_map.json`.

Versi yang dipakai saat pelatihan: scikit-learn 1.6.1, TensorFlow 2.21.0, Keras 3.13.2 (lihat `requirements.txt`). Hasil Model A seharusnya sama persis. Hasil Model B bisa sedikit berbeda antar-run.

## 9. File model

File model hasil pelatihan disimpan di Google Drive:

https://drive.google.com/drive/folders/1BzrFQgdufLYT6HWVctq-IwfPxE_H0sgB?usp=sharing

Isi folder yang terkait model:

- `intent_tfidf_logreg.joblib`: Model A, yang dipakai di layanan
- `intent_keras_mlp.keras`: Model B, hanya sebagai pembanding
- `label_map.json`: urutan label

Akses diberikan ke `capstone@student.devacademy.id`. Salinan Model A dan `label_map.json` juga ada di repo `ai-chatbot`, folder `models/intent/`.

## 10. Penggunaan AI
- Alat yang dipakai: Claude, sebagai asisten selama pengerjaan.
- Data: ke-300 kalimat di `intent_dataset_300.csv` disusun tim Data Science dengan template dan bantuan AI. Kalimat kelas `di_luar_konteks` juga dibuat dengan bantuan AI. Di dataset kalimat itu ditandai `sintetis_llm` dan belum selesai ditinjau manusia.
- Notebook: kode tiap sel disusun dengan bantuan AI dan checking manual agar sesuai konteks, lalu saya jalankan sendiri di Colab. Saya sendiri yang mengisi kamus singkatan dan memeriksa daftar kesalahan model.
- README: draf teksnya dibantu AI, lalu saya periksa dan sesuaikan. Angka pelatihan dan uji internal berasal dari hasil notebook, sedangkan angka uji eksternal berasal dari skrip evaluasi terpisah yang saya jalankan sendiri di laptop, di luar notebook..
- Yang tidak dilakukan: AI tidak dipakai sebagai model utama, tidak ada AutoML, dan model dilatih sendiri dari data tim.
- Data pelanggan: tidak ada data pribadi pelanggan Kalerose yang dimasukkan ke AI.
