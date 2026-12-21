"""
Sales Analytics Dashboard - versi 1.1
Jalankan dari folder proyek (sales-analytics):
    streamlit run app/app.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sales.parquet"
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

st.set_page_config(page_title="Sales Analytics", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------
# 1. Load data (di-cache: hanya dibaca sekali, bukan setiap filter berubah)
# ----------------------------------------------------------------------------
def unduh_dari_kaggle() -> pd.DataFrame:
    """Dipakai saat online (file parquet tidak ada): unduh data langsung dari Kaggle.

    Token Kaggle dibaca dari Secrets Streamlit (KAGGLE_API_TOKEN), tidak pernah
    ditulis di kode atau di-upload ke GitHub.
    """
    import os
    try:
        os.environ["KAGGLE_API_TOKEN"] = st.secrets["KAGGLE_API_TOKEN"]
    except Exception:
        st.error("Data tidak ditemukan dan token Kaggle belum diatur di Secrets "
                 "(KAGGLE_API_TOKEN). Lihat README untuk cara menjalankan.")
        st.stop()
    import kagglehub  # di-import setelah token di-set

    folder = Path(kagglehub.competition_download("store-sales-time-series-forecasting"))
    train = pd.read_csv(folder / "train.csv", parse_dates=["date"],
                        usecols=["date", "store_nbr", "family", "sales", "onpromotion"])
    stores = pd.read_csv(folder / "stores.csv", usecols=["store_nbr", "city", "type"])
    data = train.merge(stores, on="store_nbr")
    for kolom in ["family", "city", "type"]:
        data[kolom] = data[kolom].astype("category")
    return data


@st.cache_data(show_spinner="Menyiapkan data (pertama kali bisa sekitar 1 menit)...")
def load_data() -> pd.DataFrame:
    if DATA_PATH.exists():                 # di laptop: pakai file parquet buatan notebook
        return pd.read_parquet(DATA_PATH)
    return unduh_dari_kaggle()             # online: unduh dari Kaggle


def format_angka(x: float) -> str:
    """1234567 -> '1,23 jt', 12345 -> '12,3 rb'."""
    if abs(x) >= 1e9:
        return f"{x / 1e9:,.2f} M".replace(".", ",")
    if abs(x) >= 1e6:
        return f"{x / 1e6:,.2f} jt".replace(".", ",")
    if abs(x) >= 1e3:
        return f"{x / 1e3:,.1f} rb".replace(".", ",")
    return f"{x:,.0f}"


df = load_data()

# ----------------------------------------------------------------------------
# 2. Sidebar: filter
# ----------------------------------------------------------------------------
st.sidebar.header("Filter")

tgl_min, tgl_max = df["date"].min().date(), df["date"].max().date()
rentang = st.sidebar.date_input(
    "Rentang tanggal",
    value=((pd.Timestamp(tgl_max) - pd.DateOffset(months=6)).date(), tgl_max),
    min_value=tgl_min, max_value=tgl_max,
)
if not isinstance(rentang, tuple) or len(rentang) != 2:
    st.info("Pilih tanggal awal dan tanggal akhir di sidebar.")
    st.stop()
mulai, akhir = pd.Timestamp(rentang[0]), pd.Timestamp(rentang[1])

tipe = st.sidebar.multiselect("Tipe toko", sorted(df["type"].unique()))
kota = st.sidebar.multiselect("Kota", sorted(df["city"].unique()))
kategori = st.sidebar.multiselect("Kategori produk", sorted(df["family"].unique()))
resolusi = st.sidebar.radio("Tampilkan tren per", ["Hari", "Minggu", "Bulan"], index=1)

st.sidebar.caption("Filter yang dikosongkan berarti semua dipilih.")


def terapkan_filter(data: pd.DataFrame, dari: pd.Timestamp, sampai: pd.Timestamp) -> pd.DataFrame:
    m = data["date"].between(dari, sampai)
    if tipe:
        m &= data["type"].isin(tipe)
    if kota:
        m &= data["city"].isin(kota)
    if kategori:
        m &= data["family"].isin(kategori)
    return data[m]


data = terapkan_filter(df, mulai, akhir)
if data.empty:
    st.warning("Tidak ada data untuk filter ini. Coba longgarkan filternya.")
    st.stop()

# Periode pembanding: periode dengan panjang sama tepat sebelum periode terpilih
jumlah_hari = (akhir - mulai).days + 1
sebelumnya = terapkan_filter(df, mulai - pd.Timedelta(days=jumlah_hari),
                             mulai - pd.Timedelta(days=1))

# ----------------------------------------------------------------------------
# 3. Judul & KPI
# ----------------------------------------------------------------------------
st.title("📊 Sales Analytics Dashboard")
st.caption(f"Periode {mulai:%d %b %Y} – {akhir:%d %b %Y} ({jumlah_hari} hari) · "
           "Data: Corporación Favorita (Kaggle)")

total = data["sales"].sum()
total_lalu = sebelumnya["sales"].sum()
delta = (total / total_lalu - 1) * 100 if total_lalu > 0 else None

harian = data.groupby("date")["sales"].sum()
toko_aktif = data.loc[data["sales"] > 0, "store_nbr"].nunique()
buka = harian[harian > 0]                          # buang hari tutup (mis. 1 Jan)
pola = buka.groupby(buka.index.day_of_week).mean()
pola.index = [HARI[i] for i in pola.index]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total penjualan", format_angka(total),
          f"{delta:+.1f}% vs periode sebelumnya" if delta is not None else None)
k2.metric("Rata-rata per hari", format_angka(harian.mean()))
k3.metric("Toko aktif", f"{toko_aktif}")
k4.metric("Hari paling ramai", pola.idxmax(),
          f"{(pola.max() / pola.min() - 1) * 100:+.0f}% vs hari paling sepi ({pola.idxmin()})")

kat_per_total = data.groupby("family", observed=True)["sales"].sum()
k5.metric("Kategori terlaris", str(kat_per_total.idxmax()),
          f"{kat_per_total.max() / total * 100:.0f}% dari total penjualan")

# ----------------------------------------------------------------------------
# 4. Tren penjualan
# ----------------------------------------------------------------------------
st.subheader("Tren penjualan")
kode = {"Hari": "D", "Minggu": "W", "Bulan": "MS"}[resolusi]
tren = harian.resample(kode).sum().reset_index()

# Minggu/bulan yang hanya terisi sebagian (di awal/akhir rentang) disembunyikan,
# karena totalnya pasti lebih kecil dan grafik jadi terlihat "anjlok" padahal tidak.
if kode == "W":                                    # label minggu = hari Minggu (akhir minggu)
    awal_p, akhir_p = tren["date"] - pd.Timedelta(days=6), tren["date"]
elif kode == "MS":                                 # label bulan = tanggal 1
    awal_p, akhir_p = tren["date"], tren["date"] + pd.offsets.MonthEnd(0)
else:
    awal_p = akhir_p = tren["date"]
lengkap = (awal_p >= mulai) & (akhir_p <= akhir)
if lengkap.any() and not lengkap.all():
    tren = tren[lengkap]
    st.caption(f"Periode {resolusi.lower()} yang tidak penuh di awal/akhir rentang tidak ditampilkan.")

fig = px.line(tren, x="date", y="sales", labels={"date": "", "sales": "Penjualan"})
fig.update_layout(margin=dict(t=10, b=10), height=330)
st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------
# 5. Pola mingguan & kategori teratas
# ----------------------------------------------------------------------------
kiri, kanan = st.columns(2)

with kiri:
    st.subheader("Rata-rata per hari dalam seminggu")
    fig = px.bar(x=pola.index, y=pola.values, labels={"x": "", "y": "Rata-rata penjualan"})
    fig.update_layout(margin=dict(t=10, b=10), height=330)
    st.plotly_chart(fig, width="stretch")

with kanan:
    st.subheader("10 kategori terlaris")
    top_kat = (data.groupby("family", observed=True)["sales"].sum()
                   .nlargest(10).sort_values())
    fig = px.bar(x=top_kat.values, y=top_kat.index.astype(str), orientation="h",
                 labels={"x": "Total penjualan", "y": ""})
    fig.update_layout(margin=dict(t=10, b=10), height=330)
    st.plotly_chart(fig, width="stretch")

# ----------------------------------------------------------------------------
# 6. Perbandingan toko
# ----------------------------------------------------------------------------
st.subheader("Performa toko")
per_toko = (data.groupby(["store_nbr", "city", "type"], observed=True)["sales"].sum()
                .reset_index()
                .sort_values("sales", ascending=False))
per_toko = per_toko[per_toko["sales"] > 0]
per_toko["porsi_%"] = (per_toko["sales"] / per_toko["sales"].sum() * 100).round(1)

fig = px.bar(per_toko, x="store_nbr", y="sales", color="type",
             hover_data=["city", "porsi_%"],
             labels={"store_nbr": "Nomor toko", "sales": "Total penjualan", "type": "Tipe"})
fig.update_xaxes(type="category", categoryorder="total descending")
fig.update_layout(margin=dict(t=10, b=10), height=350)
st.plotly_chart(fig, width="stretch")

with st.expander("Lihat tabel per toko"):
    st.dataframe(
        per_toko.rename(columns={"store_nbr": "Toko", "city": "Kota", "type": "Tipe",
                                 "sales": "Total penjualan", "porsi_%": "Porsi (%)"}),
        hide_index=True, width="stretch",
    )
