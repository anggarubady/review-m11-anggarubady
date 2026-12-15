# Review Paper & Implementasi Deep Learning: Deteksi Pneumonia dari Citra X-Ray Dada

Repositori ini berisi tinjauan kritis (review) serta hasil uji coba implementasi model Deep Learning untuk klasifikasi penyakit pneumonia menggunakan citra rontgen dada (*Chest X-Ray*), sebagai bagian dari tugas mata kuliah *The Implementation of Artificial Intelligence* (Pertemuan 11).

---

## 1. Deskripsi Permasalahan
Pneumonia merupakan infeksi saluran pernapasan akut yang menjadi salah satu penyebab utama kematian balita dan lansia di seluruh dunia. Diagnosis standar yang paling umum digunakan adalah pemeriksaan citra rontgen dada (*Chest X-Ray*). Namun, interpretasi citra X-Ray secara manual membutuhkan keahlian radiolog yang tinggi dan rentan mengalami subjektivitas atau kelelahan manusia (*human error*), terutama di fasilitas kesehatan dengan rasio dokter spesialis radiologi yang terbatas dan lonjakan pasien yang tinggi.

Oleh karena itu, dibutuhkan sistem pendukung keputusan klinis (*Clinical Decision Support System*) berbasis *Computer Vision* yang mampu melakukan penyaringan awal (*screening*) citra rontgen secara cepat, objektif, dan konsisten untuk membedakan paru-paru **Normal** dengan paru-paru yang terindikasi **Pneumonia**.

---

## 2. Ringkasan Metode Machine Learning / Deep Learning
Pendekatan yang digunakan dalam penelitian acuan dan repositori ini adalah **Convolutional Neural Network (CNN)** dengan teknik **Transfer Learning**:
* **Transfer Learning (InceptionV3 / VGG16 / ResNet):** Alih-alih melatih arsitektur jaringan saraf tiruan dari nol (*from scratch*) yang membutuhkan jutaan gambar medis berlabel, model memanfaatkan bobot (*weights*) yang sudah dilatih sebelumnya pada dataset besar **ImageNet**.
* **Feature Extraction & Fine-Tuning:** Lapisan konvolusi awal dipertahankan untuk menangkap fitur visual dasar (tepi, tekstur, kontras bayangan paru), sementara lapisan akhir (*fully connected / dense layers*) dimodifikasi dan dilatih ulang khusus untuk klasifikasi biner (*Normal* vs *Pneumonia*).

---

## 3. Alur Proses (Pipeline)
Alur pengerjaan dari data mentah hingga evaluasi model berjalan dalam tiga tahap utama:

1. **Pra-pemrosesan Data (*Preprocessing*):**
   * **Resizing & Normalisasi:** Menyeragamkan dimensi seluruh gambar X-Ray (misalnya ke ukuran `224x224` atau `150x150` piksel) serta melakukan penskalaan nilai piksel dari rentang `[0, 255]` menjadi `[0, 1]` agar proses konvergensi gradien lebih stabil.
   * **Data Augmentation:** Menerapkan transformasi acak seperti rotasi ringan, *zoom*, *horizontal flip*, dan pergeseran (*width/height shift*) pada data latih untuk mengatasi ketidakseimbangan jumlah kelas (*class imbalance*) antara sampel Pneumonia dan Normal serta mencegah *overfitting*.

2. **Pemodelan (*Modeling*):**
   * Memuat arsitektur dasar *pre-trained* CNN tanpa lapisan klasifikasi teratas (`include_top=False`).
   * Menambahkan lapisan *Global Average Pooling* atau *Flatten*, diikuti lapisan *Dense* dengan aktivasi `ReLU`, *Dropout* untuk regularisasi, dan lapisan output dengan fungsi aktivasi `Sigmoid` (untuk klasifikasi 2 kelas).
   * Melatih model menggunakan *optimizer* **Adam** dan fungsi kerugian **Binary Cross-Entropy**.

3. **Evaluasi (*Evaluation*):**
   * Mengukur performa model pada data uji (*test set*) yang belum pernah dilihat sebelumnya menggunakan metrik **Accuracy**, **Precision**, **Recall (Sensitivity)**, **F1-Score**, serta **Confusion Matrix** dan kurva **ROC-AUC**.

---

## 4. Kelebihan dan Keterbatasan

### Kelebihan
* **Efisiensi Komputasi & Data:** Penggunaan *Transfer Learning* membuat model mampu mencapai akurasi tinggi (>90%) meskipun jumlah dataset medis yang tersedia relatif terbatas (sekitar 5.800 citra).
* **Kecepatan Inferensi:** Setelah dilatih, model dapat memprediksi ratusan citra X-Ray hanya dalam hitungan detik, sehingga sangat membantu proses triase cepat di IGD atau puskesmas daerah.
* **Ekstraksi Fitur Otomatis:** Model tidak memerlukan rekayasa fitur manual (*hand-crafted features*) untuk mengenali pola kabut/opasitas (*infiltrates*) pada paru-paru.

### Keterbatasan
* **Bias Demografis Dataset:** Dataset rujukan (Guangzhou Women and Children’s Medical Center) sebagian besar berasal dari pasien anak-anak usia 1–5 tahun, sehingga generalisasi model jika langsung diterapkan pada pasien dewasa atau lansia berpotensi menurun.
* **Sifat *Black-Box*:** Prediksi standar CNN hanya mengeluarkan probabilitas tanpa menunjukkan area spesifik pada paru-paru yang menjadi dasar keputusan, sehingga dokter sulit memverifikasi alasan diagnosis secara visual tanpa bantuan teknik *Explainable AI* seperti Grad-CAM.
* **Keterbatasan Klasifikasi Biner:** Model hanya membedakan normal dan pneumonia secara umum, belum membedakan secara spesifik antara pneumonia akibat bakteri atau virus yang membutuhkan penanganan obat berbeda (antibiotik vs suportif).

---

## 5. Insight yang Diperoleh
1. **Pentingnya Metrik *Recall* dibanding *Accuracy* dalam Konteks Medis:** Dalam kasus medis seperti deteksi pneumonia, kesalahan prediksi *False Negative* (pasien sakit tetapi diprediksi sehat) jauh lebih berbahaya daripada *False Positive*. Oleh karena itu, evaluasi tidak boleh hanya terpaku pada akurasi keseluruhan, melainkan harus memprioritaskan nilai *Recall* yang tinggi.
2. **Urgensi *Explainable AI* (XAI) untuk Adopsi Klinis:** Agar sistem AI benar-benar dipercaya dan digunakan oleh dokter di rumah sakit, integrasi visualisasi seperti **Grad-CAM** (*Gradient-weighted Class Activation Mapping*) sangat krusial untuk menyoroti area paru-paru yang bermasalah sebagai bukti pendukung bagi radiolog.
3. **Kualitas Data & Standarisasi Alat:** Perbedaan kalibrasi mesin X-Ray antar rumah sakit dapat memengaruhi tingkat kecerahan dan kontras gambar, sehingga proses normalisasi dan augmentasi pencahayaan menjadi kunci ketahanan (*robustness*) model di dunia nyata.

---

## 6. Uji Coba Notebook di Google Colab
Berikut adalah dokumentasi hasil pengujian notebook `copy of chest_xray.ipynb` dari repositori acuan pada lingkungan Google Colab (runtime GPU T4):

* **Status Uji Coba:** Berhasil dijalankan hingga tahap pelatihan model CNN (*3 Epoch*) dan penyimpanan model (`xray_model.hdf5`).
* **Penyesuaian Teknis yang Dilakukan:**
  1. Menghubungkan dataset *Chest X-Ray Pneumonia* (5.216 citra latih dan 624 citra uji) secara langsung ke lingkungan lokal Colab menggunakan `kagglehub` sebagai pengganti direktori Google Drive pribadi milik penulis repositori.
  2. Memperbarui pemanggilan lapisan `layers.experimental.preprocessing.Rescaling` menjadi `layers.Rescaling` agar kompatibel dengan versi TensorFlow/Keras terbaru di Colab.
* **Hasil Pelatihan Model:**
  Model mencapai akurasi pelatihan sebesar **97,35%** (`loss: 0.0729`) dan akurasi validasi sebesar **75,96%** (`val_loss: 1.0725`) pada epoch ke-3. Perbedaan antara akurasi latih dan validasi ini menunjukkan indikasi awal *overfitting* karena keterbatasan jumlah epoch dan belum diterapkannya regularisasi *Dropout*.

## Screenshot Hasil Colab Awal
![Screenshot Hasil Colab](chest%20error.png)

## Screenshot Hasil Perbaikan 1
![Hasil Perbaikan 1](Hasil_Perbaikan.png)

## Screenshot Hasil Perbaikan 2
![Hasil Perbaikan 2](Hasil_Perbaikan2.png)

---

## 7. Sumber Referensi
1. **Paper Utama:**  
   Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C., Liang, H., Baxter, S. L., ... & Zhang, K. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*. Cell, 172(5), 1122-1131.  
   **DOI / Link:** [https://doi.org/10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010)

2. **Repositori GitHub Acuan:**  
   Mobarak, I. Pneumonia Detection using Chest X-ray Images. 
   **Link Repositori:** [https://github.com/inuwamobarak/chest-xray-pneumonia-detection](https://github.com/inuwamobarak/chest-xray-pneumonia-detection)
