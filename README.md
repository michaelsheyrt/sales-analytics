# 📊 Sales Analytics Dashboard

Dashboard interaktif untuk menganalisis penjualan ritel: tren, pola mingguan, efek gajian, efek promo, dan performa toko. Dibangun dengan Python, pandas, Plotly, dan Streamlit.

🔗 **Demo online:** https://michaelsheyrt-sales-analytics.streamlit.app

![Tampilan dashboard](docs/dashboard.png)

## Latar belakang

Pemilik bisnis ritel sering punya banyak data penjualan, tapi jarang punya waktu untuk mengolahnya menjadi keputusan: kapan stok harus ditambah, kapan promo paling efektif, toko mana yang perlu perhatian. Proyek ini mengubah data penjualan harian menjadi dashboard yang bisa langsung dibaca dan difilter.

## Data

Dataset **Store Sales – Time Series Forecasting** dari Kaggle (jaringan supermarket Corporación Favorita, Ekuador):

- 3.000.888 baris penjualan harian, Januari 2013 – Agustus 2017
- 54 toko, 33 kategori produk
- Info tambahan: lokasi dan tipe toko, promo, hari libur

Data tidak disertakan di repository ini. Unduh dari [halaman kompetisi Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data), lalu taruh file CSV-nya di folder `data/`.

## Temuan utama

1. **Penjualan nol perlu dibaca hati-hati.** 31% baris bernilai 0, terutama karena kategori non-makanan (Books, Baby Care) jarang dijual dan beberapa toko baru buka di tengah periode (toko 52 baru buka April 2017). Nol sebelum toko buka bukan berarti "tidak laku", sehingga dikeluarkan dari perhitungan rata-rata.
2. **Tren naik.** Total penjualan harian naik dari sekitar 0,35 juta (2013) menjadi sekitar 0,85 juta (2017), dengan lonjakan menjelang akhir tahun dan hampir nol setiap 1 Januari (toko tutup). Ada lonjakan sekitar April–Mei 2016 yang bertepatan dengan gempa di Ekuador (16 April 2016).
3. **Akhir pekan paling ramai.** Rata-rata penjualan hari Minggu sekitar 60% lebih tinggi daripada hari Kamis (hari paling sepi).
4. **Efek gajian.** Puncak penjualan terjadi 1–2 hari *setelah* gajian akhir bulan (tertinggi di tanggal 2), sedangkan titik terendah ada di tanggal 25–28. Efek gajian tanggal 15 lebih kecil.
5. **Efek promo berbeda per kategori.** Penjualan Beverages dan Produce naik sekitar 1,8–1,9 kali saat ada promo, sedangkan Hardware dan Home Appliances hampir tidak terpengaruh. Catatan: ini korelasi, bukan bukti sebab-akibat, karena promo bisa bertepatan dengan musim ramai.
6. **Toko tipe A paling besar.** Rata-rata penjualan harian toko tipe A sekitar 17–37 ribu, sekitar 2–4 kali lipat toko tipe C. Arti tipe toko tidak dijelaskan di dataset, jadi ini dugaan dari data.

## Fitur dashboard

- **Upload data sendiri (CSV/Excel):** kolom tanggal, penjualan, produk, dan cabang ditebak otomatis; format `Rp 1.250.000` dan data per transaksi didukung. Tersedia template dan contoh data kedai kopi (fiktif).
- Filter rentang tanggal, tipe toko, kota, dan kategori produk
- KPI: total penjualan (dibanding periode sebelumnya), rata-rata per hari, jumlah toko aktif, hari paling ramai, kategori terlaris
- Grafik tren harian, mingguan, atau bulanan (periode yang tidak penuh di ujung rentang disembunyikan supaya tidak menyesatkan)
- Pola penjualan per hari dalam seminggu dan 10 kategori terlaris
- Perbandingan performa antar toko

## Cara menjalankan

```bash
git clone https://github.com/michaelsheyrt/sales-analytics.git
cd sales-analytics
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux
python -m pip install -r requirements.txt
python -m pip install jupyter      # untuk menjalankan notebook
```

1. Unduh data dari Kaggle ke folder `data/`.
2. Jalankan notebook `notebooks/01_eksplorasi.ipynb` sampai sel terakhir untuk membuat `data/sales.parquet`.
3. Jalankan dashboard:

```bash
streamlit run app/app.py
```

## Struktur proyek

```
sales-analytics/
├── app/app.py                       # dashboard Streamlit
├── notebooks/01_eksplorasi.ipynb    # eksplorasi data & temuan
├── requirements.txt
└── data/                            # (tidak di-upload) file CSV dari Kaggle
```

## Rencana pengembangan

- [x] Upload CSV sendiri, supaya dashboard bisa dipakai untuk data bisnis lain
- [ ] Forecasting penjualan 16 hari ke depan (LightGBM) dan rekomendasi stok
- [x] Deploy online di Streamlit Community Cloud
