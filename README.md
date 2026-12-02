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
| `data/intent_dataset_300.csv` | 300 kalimat | Tim Data Science | [CEK: konfirmasi ke Fio, baris mana yang ditulis tangan dan mana yang dari template] |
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
   ("yg" menjadi "yang", "brp" menjadi "berapa"). [CEK: pastikan jumlahnya sama dengan kamus di notebook]

Kamus singkatan disusun hanya dari data latih, tanpa melihat data uji.

Dua hal yang sengaja tidak dilakukan:

- Stopword tidak dibuang. Kata seperti "berapa", "ada", dan "mau" biasanya
  dianggap tidak penting, tetapi di sini justru menjadi penanda intent.
- Tidak ada stemming. Kalimatnya pendek, dan variasi ejaan sudah ditangani
  oleh fitur TF-IDF tingkat karakter.

Fungsi yang sama harus dipakai saat model digunakan di layanan chatbot. Kalau
cara membersihkan teks berbeda antara pelatihan dan pemakaian, tebakan model
menurun tanpa ada pesan error.
