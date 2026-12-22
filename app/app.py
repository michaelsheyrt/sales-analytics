"""
Sales Analytics Dashboard - versi 2.0 (analisis + prediksi 16 hari)
Jalankan dari folder proyek (sales-analytics):
    streamlit run app/app.py
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from data_upload import (LABEL, TIDAK_ADA, baca_file, ke_format_standar,
                         tebak_kolom, template_csv)
from forecast import HORIZON, jalankan, siapkan_harian

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "sales.parquet"
CONTOH_PATH = ROOT / "contoh" / "contoh_data_kedai_kopi.csv"
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

st.set_page_config(page_title="Sales Analytics", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------
# 1a. Data contoh (supermarket Favorita) - di-cache, hanya dibaca sekali
# ----------------------------------------------------------------------------
def folder_kaggle(berhenti_jika_gagal: bool = True) -> Path:
    """Folder berisi CSV kompetisi Kaggle: folder data/ di laptop, atau unduh saat online.

    Token Kaggle dibaca dari Secrets Streamlit (KAGGLE_API_TOKEN), tidak pernah
    ditulis di kode atau di-upload ke GitHub.
    """
    lokal = ROOT / "data"
    if (lokal / "holidays_events.csv").exists():
        return lokal
    import os
    try:
        os.environ["KAGGLE_API_TOKEN"] = st.secrets["KAGGLE_API_TOKEN"]
    except Exception:
        if not berhenti_jika_gagal:
            raise RuntimeError("Token Kaggle belum diatur")
        st.error("Data tidak ditemukan dan token Kaggle belum diatur di Secrets "
                 "(KAGGLE_API_TOKEN). Lihat README untuk cara menjalankan.")
        st.stop()
    import kagglehub  # di-import setelah token di-set
    return Path(kagglehub.competition_download("store-sales-time-series-forecasting"))


def unduh_dari_kaggle() -> pd.DataFrame:
    """Dipakai saat online (file parquet tidak ada): baca data langsung dari Kaggle."""
    folder = folder_kaggle()
    train = pd.read_csv(folder / "train.csv", parse_dates=["date"],
                        usecols=["date", "store_nbr", "family", "sales", "onpromotion"])
    stores = pd.read_csv(folder / "stores.csv", usecols=["store_nbr", "city", "type"])
    data = train.merge(stores, on="store_nbr")
    for kolom in ["family", "city", "type"]:
        data[kolom] = data[kolom].astype("category")
    return data


@st.cache_data(show_spinner="Menyiapkan data (pertama kali bisa sekitar 1 menit)...")
def load_data_contoh() -> pd.DataFrame:
    if DATA_PATH.exists():                 # di laptop: pakai file parquet buatan notebook
        return pd.read_parquet(DATA_PATH)
    return unduh_dari_kaggle()             # online: unduh dari Kaggle


@st.cache_data(show_spinner=False)
def load_ekstra_kaggle() -> tuple[frozenset, pd.DataFrame]:
    """Hari libur nasional + jadwal promo 16 hari ke depan (test.csv) untuk prediksi."""
    folder = folder_kaggle(berhenti_jika_gagal=False)
    libur = pd.read_csv(folder / "holidays_events.csv", parse_dates=["date"])
    libur = frozenset(libur.loc[(libur["locale"] == "National") & (~libur["transferred"]), "date"])
    promo = pd.read_csv(folder / "test.csv", parse_dates=["date"],
                        usecols=["date", "store_nbr", "family", "onpromotion"])
    return libur, promo


# ----------------------------------------------------------------------------
# 1b. Data milik pengguna (upload CSV/Excel)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Membaca file...")
def baca_upload(nama: str, isi: bytes) -> pd.DataFrame:
    return baca_file(nama, isi)


@st.cache_data(show_spinner="Mengolah data...")
def olah_upload(raw: pd.DataFrame, pilihan: tuple) -> tuple[pd.DataFrame, list[str]]:
    return ke_format_standar(raw, dict(pilihan))


def halaman_panduan_upload():
    st.title("📊 Sales Analytics Dashboard")
    st.subheader("Analisis data penjualanmu sendiri")
    st.markdown(
        "Upload file **CSV atau Excel** berisi data penjualan di sidebar kiri.\n\n"
        "**Yang wajib ada:** kolom **tanggal** dan kolom **nilai penjualan** "
        "(boleh pakai format `Rp 25.000`).\n\n"
        "**Opsional:** kolom **produk/kategori** dan kolom **toko/cabang**. "
        "Data per transaksi (banyak baris per hari) juga bisa, nanti dijumlahkan otomatis.\n\n"
        "🔒 File hanya diproses selama halaman ini dibuka dan tidak disimpan."
    )
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Unduh template CSV", template_csv(),
                       "template_penjualan.csv", "text/csv")
    if CONTOH_PATH.exists():
        c2.download_button("⬇️ Unduh contoh data (kedai kopi fiktif)",
                           CONTOH_PATH.read_bytes(), CONTOH_PATH.name, "text/csv")
    st.stop()


def siapkan_data_upload(file) -> tuple[pd.DataFrame, str, tuple]:
    try:
        raw = baca_upload(file.name, file.getvalue())
    except Exception as e:
        st.error(f"File tidak bisa dibaca: {e}")
        st.stop()
    if raw.empty:
        st.error("File-nya kosong.")
        st.stop()

    kolom = [str(k) for k in raw.columns]
    raw.columns = kolom
    with st.sidebar.expander("Pengaturan kolom", expanded=True):
        st.caption("Sudah ditebak otomatis. Ubah kalau kurang tepat.")
        pilihan = {}
        for jenis in ["date", "sales", "family", "store_nbr"]:
            wajib = jenis in ("date", "sales")
            opsi = kolom if wajib else [TIDAK_ADA] + kolom
            tebakan = tebak_kolom(kolom, jenis)
            idx = opsi.index(tebakan) if tebakan in opsi else 0
            pilihan[jenis] = st.selectbox(LABEL[jenis] + (" *" if wajib else ""), opsi,
                                          index=idx, key=f"kolom_{jenis}")

    data, catatan = olah_upload(raw, tuple(pilihan.items()))
    for c in catatan:
        st.sidebar.warning(c)
    if data.empty:
        st.error("Tidak ada baris yang bisa dipakai. Cek lagi pilihan kolom tanggal "
                 "dan nilai penjualan di sidebar.")
        st.stop()
    kunci = (file.name, file.size, tuple(pilihan.items()))
    return data, f"File: {file.name}", kunci


def tampilkan(fig, tinggi: int = 330, sumbu_angka: str = "y"):
    """Gaya seragam untuk semua grafik + angka format Indonesia (90.000.000, bukan 90M,
    karena 'M' di Plotly berarti juta, sedangkan di KPI kita 'M' bisa terbaca miliar)."""
    fig.update_layout(margin=dict(t=10, b=10), height=tinggi, separators=",.")
    if sumbu_angka == "y":
        fig.update_yaxes(tickformat=",.0f")
    else:
        fig.update_xaxes(tickformat=",.0f")
    st.plotly_chart(fig, width="stretch")


def format_angka(x: float) -> str:
    """1234567 -> '1,23 jt', 12345 -> '12,3 rb', 2e9 -> '2,00 miliar'."""
    if abs(x) >= 1e9:
        return f"{x / 1e9:,.2f} miliar".replace(".", ",")
    if abs(x) >= 1e6:
        return f"{x / 1e6:,.2f} jt".replace(".", ",")
    if abs(x) >= 1e3:
        return f"{x / 1e3:,.1f} rb".replace(".", ",")
    return f"{x:,.0f}"


# ----------------------------------------------------------------------------
# 2. Sidebar: pilih sumber data
# ----------------------------------------------------------------------------
st.sidebar.header("Sumber data")
sumber = st.sidebar.radio("Data yang dianalisis",
                          ["Contoh: supermarket (Kaggle)", "Upload data sendiri"],
                          label_visibility="collapsed")

if sumber.startswith("Upload"):
    file = st.sidebar.file_uploader("File CSV atau Excel", type=["csv", "xlsx"])
    if file is None:
        halaman_panduan_upload()
    df, label_sumber, kunci_sumber = siapkan_data_upload(file)
else:
    df = load_data_contoh()
    label_sumber = "Data: Corporación Favorita (Kaggle)"
    kunci_sumber = ("kaggle",)

# Bagian dashboard yang hanya muncul kalau datanya punya informasi tersebut
ada_toko = df["store_nbr"].nunique() > 1
ada_kategori = df["family"].nunique() > 1
ada_kota = df["city"].nunique() > 1
ada_tipe = df["type"].nunique() > 1

# ----------------------------------------------------------------------------
# 3. Sidebar: filter
# ----------------------------------------------------------------------------
st.sidebar.header("Filter")

tgl_min, tgl_max = df["date"].min().date(), df["date"].max().date()
awal_default = max(tgl_min, (pd.Timestamp(tgl_max) - pd.DateOffset(months=6)).date())
rentang = st.sidebar.date_input("Rentang tanggal", value=(awal_default, tgl_max),
                                min_value=tgl_min, max_value=tgl_max)
if not isinstance(rentang, tuple) or len(rentang) != 2:
    st.info("Pilih tanggal awal dan tanggal akhir di sidebar.")
    st.stop()
mulai, akhir = pd.Timestamp(rentang[0]), pd.Timestamp(rentang[1])

tipe = st.sidebar.multiselect("Tipe toko", sorted(df["type"].unique())) if ada_tipe else []
kota = st.sidebar.multiselect("Kota", sorted(df["city"].unique())) if ada_kota else []
toko = (st.sidebar.multiselect("Toko / cabang", sorted(df["store_nbr"].astype(str).unique()))
        if ada_toko and sumber.startswith("Upload") else [])
kategori = (st.sidebar.multiselect("Kategori produk", sorted(df["family"].unique()))
            if ada_kategori else [])
resolusi = st.sidebar.radio("Tampilkan tren per", ["Hari", "Minggu", "Bulan"], index=1)

st.sidebar.caption("Filter yang dikosongkan berarti semua dipilih.")


def terapkan_filter(data: pd.DataFrame, dari=None, sampai=None) -> pd.DataFrame:
    """Filter sidebar. Tanpa dari/sampai: semua tanggal (dipakai untuk prediksi)."""
    m = data["date"].between(dari, sampai) if dari is not None else pd.Series(True, index=data.index)
    if tipe:
        m &= data["type"].isin(tipe)
    if kota:
        m &= data["city"].isin(kota)
    if toko:
        m &= data["store_nbr"].astype(str).isin(toko)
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
# 4. Judul & KPI
# ----------------------------------------------------------------------------
st.title("📊 Sales Analytics Dashboard")
st.caption(f"{label_sumber}")
tab_analisis, tab_prediksi = st.tabs(["📈 Analisis", f"🔮 Prediksi {HORIZON} hari ke depan"])

with tab_analisis:
    st.caption(f"Periode {mulai:%d %b %Y} – {akhir:%d %b %Y} ({jumlah_hari} hari)")

    total = data["sales"].sum()
    total_lalu = sebelumnya["sales"].sum()
    delta = (total / total_lalu - 1) * 100 if total_lalu > 0 else None

    # Hari tanpa transaksi diisi 0 supaya rata-rata per hari tidak "terlalu bagus"
    harian = (data.groupby("date")["sales"].sum()
                  .reindex(pd.date_range(mulai, akhir), fill_value=0)
                  .rename_axis("date"))
    buka = harian[harian > 0]                          # buang hari tutup (mis. 1 Jan)
    pola = buka.groupby(buka.index.day_of_week).mean()
    pola.index = [HARI[i] for i in pola.index]

    # Format tiap KPI: (judul, nilai, keterangan kecil, tooltip)
    kpi = [("Total penjualan", format_angka(total),
            f"{delta:+.1f}% vs periode sebelumnya".replace(".", ",") if delta is not None else None, None),
           ("Rata-rata per hari", format_angka(harian.mean()), None, None)]
    if ada_toko:
        kpi.append(("Toko aktif", f"{data.loc[data['sales'] > 0, 'store_nbr'].nunique()}", None, None))
    else:
        kpi.append(("Hari ada penjualan", f"{(harian > 0).sum()} dari {jumlah_hari}", None, None))
    if len(pola) >= 2:
        kpi.append(("Hari paling ramai", pola.idxmax(),
                    f"{(pola.max() / pola.min() - 1) * 100:+.0f}% vs hari paling sepi ({pola.idxmin()})", None))
    if ada_kategori:
        kat_per_total = data.groupby("family", observed=True)["sales"].sum()
        nama = str(kat_per_total.idxmax())
        kpi.append(("Kategori terlaris", nama if len(nama) <= 14 else nama[:13] + "…",
                    f"{kat_per_total.max() / total * 100:.0f}% dari total penjualan" if total else None,
                    nama))

    for kolom_st, (judul, nilai, keterangan, tooltip) in zip(st.columns(len(kpi)), kpi):
        kolom_st.metric(judul, nilai, keterangan, help=tooltip)

    # ----------------------------------------------------------------------------
    # 5. Tren penjualan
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

    fig = px.line(tren, x="date", y="sales", labels={"date": "", "sales": "Penjualan"}, markers=len(tren) < 40)
    tampilkan(fig)

    # ----------------------------------------------------------------------------
    # 6. Pola mingguan & kategori teratas
    # ----------------------------------------------------------------------------
    kiri, kanan = st.columns(2) if ada_kategori else (st.container(), None)

    with kiri:
        st.subheader("Rata-rata per hari dalam seminggu")
        fig = px.bar(x=pola.index, y=pola.values, labels={"x": "", "y": "Rata-rata penjualan"})
        tampilkan(fig)

    if kanan is not None:
        with kanan:
            st.subheader("10 kategori terlaris")
            top_kat = (data.groupby("family", observed=True)["sales"].sum()
                           .nlargest(10).sort_values())
            fig = px.bar(x=top_kat.values, y=top_kat.index.astype(str), orientation="h",
                         labels={"x": "Total penjualan", "y": ""})
            tampilkan(fig, sumbu_angka="x")

    # ----------------------------------------------------------------------------
    # 7. Perbandingan toko
    # ----------------------------------------------------------------------------
    if ada_toko:
        st.subheader("Performa toko")
        per_toko = (data.groupby(["store_nbr", "city", "type"], observed=True)["sales"].sum()
                        .reset_index()
                        .sort_values("sales", ascending=False))
        per_toko = per_toko[per_toko["sales"] > 0]
        per_toko["porsi_%"] = (per_toko["sales"] / per_toko["sales"].sum() * 100).round(1)

        fig = px.bar(per_toko, x="store_nbr", y="sales", color="type" if ada_tipe else None,
                     hover_data=["city", "porsi_%"] if ada_kota else ["porsi_%"],
                     labels={"store_nbr": "Toko", "sales": "Total penjualan", "type": "Tipe"})
        fig.update_xaxes(type="category", categoryorder="total descending")
        tampilkan(fig, 350)

        kolom_tabel = ["store_nbr"] + (["city"] if ada_kota else []) + (["type"] if ada_tipe else []) \
            + ["sales", "porsi_%"]
        with st.expander("Lihat tabel per toko"):
            st.dataframe(
                per_toko[kolom_tabel].rename(columns={"store_nbr": "Toko", "city": "Kota", "type": "Tipe",
                                                      "sales": "Total penjualan", "porsi_%": "Porsi (%)"}),
                hide_index=True, width="stretch",
            )


# ----------------------------------------------------------------------------
# 8. Prediksi 16 hari ke depan
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Melatih model prediksi (biasanya 5–30 detik)...", max_entries=20)
def hitung_prediksi(kunci: tuple, _data: pd.DataFrame, _libur: frozenset, _promo) -> dict:
    """`kunci` menentukan cache (sumber data + filter); argumen berawalan _ tidak di-hash."""
    return jalankan(siapkan_harian(_data), set(_libur), _promo)


with tab_prediksi:
    data_semua = terapkan_filter(df)                 # filter toko/kategori, SEMUA tanggal
    akhir_data = data_semua["date"].max()
    st.caption(f"Prediksi penjualan per kategori untuk {HORIZON} hari setelah data terakhir "
               f"({akhir_data:%d %b %Y}). Filter toko dan kategori di sidebar ikut dipakai; "
               "rentang tanggal tidak berpengaruh.")

    libur, promo_depan = frozenset(), None
    if kunci_sumber == ("kaggle",):
        try:
            libur, test = load_ekstra_kaggle()
            toko_terpilih = data_semua["store_nbr"].unique()
            promo_depan = (test[test["store_nbr"].isin(toko_terpilih)]
                           .groupby(["date", "family"], as_index=False)["onpromotion"].sum())
        except Exception:
            st.caption("Data libur & jadwal promo tidak tersedia, prediksi tanpa informasi itu.")

    kunci = (kunci_sumber, tuple(tipe), tuple(kota), tuple(toko), tuple(kategori))
    try:
        hasil = hitung_prediksi(kunci, data_semua, libur, promo_depan)
    except ValueError as e:
        st.info(str(e))
        st.stop()

    pred, bt = hasil["prediksi"], hasil["backtest"]
    total_harian = data_semua.groupby("date")["sales"].sum()
    total_lalu = total_harian[total_harian.index > akhir_data - pd.Timedelta(days=HORIZON)].sum()
    total_depan = pred["prediksi"].sum()

    p1, p2, p3 = st.columns(3)
    p1.metric(f"Prediksi total {HORIZON} hari", format_angka(total_depan),
              f"{(total_depan / total_lalu - 1) * 100:+.1f}% vs {HORIZON} hari terakhir".replace(".", ",")
              if total_lalu else None)
    p2.metric("Rata-rata meleset", f"{hasil['wape_model'] * 100:.1f}%".replace(".", ","),
              f"metode sederhana: {hasil['wape_baseline'] * 100:.1f}%".replace(".", ","),
              delta_color="off", delta_arrow="off",
              help=f"Diuji dengan menebak {HORIZON} hari terakhir di data tanpa melihatnya dulu. "
                   "Metode sederhana = 'sama dengan minggu lalu'.")
    p3.metric("Periode prediksi", f"{pred['date'].min():%d %b} – {pred['date'].max():%d %b %Y}")

    # Grafik total: 8 minggu terakhir + prediksi
    riwayat = total_harian[total_harian.index > akhir_data - pd.Timedelta(days=56)]
    depan = pred.groupby("date")["prediksi"].sum()
    grafik = pd.concat([
        pd.DataFrame({"date": riwayat.index, "sales": riwayat.values, "jenis": "Aktual"}),
        pd.DataFrame({"date": depan.index, "sales": depan.values, "jenis": "Prediksi"}),
    ])
    st.subheader("Total penjualan: 8 minggu terakhir + prediksi")
    fig = px.line(grafik, x="date", y="sales", color="jenis",
                  labels={"date": "", "sales": "Penjualan", "jenis": ""},
                  color_discrete_map={"Aktual": "#5B9BD5", "Prediksi": "#F28C28"})
    fig.add_vline(x=akhir_data, line_dash="dash", line_color="gray")
    tampilkan(fig)

    # Tabel per kategori
    st.subheader("Prediksi per kategori")
    lalu_kat = (data_semua[data_semua["date"] > akhir_data - pd.Timedelta(days=HORIZON)]
                .groupby("family", observed=True)["sales"].sum())
    lalu_kat.index = lalu_kat.index.astype(str)
    tabel = pred.groupby("family", observed=True)["prediksi"].sum().to_frame("prediksi")
    tabel.index = tabel.index.astype(str)
    tabel["lalu"] = lalu_kat.reindex(tabel.index).fillna(0)
    tabel["perubahan"] = (tabel["prediksi"] / tabel["lalu"].replace(0, float("nan")) - 1) * 100
    wape_kat = hasil["wape_per_kategori"].copy()
    wape_kat.index = wape_kat.index.astype(str)
    tabel["meleset"] = wape_kat.reindex(tabel.index) * 100
    tabel = tabel.sort_values("prediksi", ascending=False)
    tampil = tabel.copy()
    for kol in ["prediksi", "lalu"]:                 # 52.863.699 (format Indonesia, tanpa desimal)
        tampil[kol] = tampil[kol].map(lambda x: f"{x:,.0f}".replace(",", "."))
    tampil["perubahan"] = tampil["perubahan"].map(
        lambda x: "-" if pd.isna(x) else f"{x:+.1f}%".replace(".", ","))
    tampil["meleset"] = tampil["meleset"].map(lambda x: "-" if pd.isna(x) else f"±{x:.0f}%")
    st.dataframe(
        tampil.reset_index().rename(columns={
            "family": "Kategori", "prediksi": f"Prediksi {HORIZON} hari",
            "lalu": f"{HORIZON} hari terakhir", "perubahan": "Perubahan",
            "meleset": "Biasanya meleset"}),
        hide_index=True, width="stretch")
    st.caption("“Biasanya meleset” dihitung per kategori dari uji 16 hari terakhir. "
               "Kategori dengan penjualan sangat kecil wajar punya persentase besar.")

    unduh = pred.rename(columns={"date": "tanggal", "family": "kategori"}).copy()
    unduh["prediksi"] = unduh["prediksi"].round(1)
    st.download_button("⬇️ Unduh prediksi harian (CSV)", unduh.to_csv(index=False).encode("utf-8"),
                       "prediksi_penjualan.csv", "text/csv")

    # Detail satu kategori: riwayat, hasil uji, dan prediksi
    st.subheader("Detail per kategori")
    pilih = st.selectbox("Pilih kategori", list(tabel.index))
    riwayat_kat = (data_semua[(data_semua["family"].astype(str) == pilih)
                              & (data_semua["date"] > akhir_data - pd.Timedelta(days=56))]
                   .groupby("date")["sales"].sum())
    bt_kat = bt[bt["family"].astype(str) == pilih]
    pred_kat = pred[pred["family"].astype(str) == pilih]
    grafik = pd.concat([
        pd.DataFrame({"date": riwayat_kat.index, "sales": riwayat_kat.values, "jenis": "Aktual"}),
        pd.DataFrame({"date": bt_kat["date"], "sales": bt_kat["prediksi"], "jenis": "Uji model (16 hari terakhir)"}),
        pd.DataFrame({"date": pred_kat["date"], "sales": pred_kat["prediksi"], "jenis": "Prediksi"}),
    ])
    fig = px.line(grafik, x="date", y="sales", color="jenis",
                  labels={"date": "", "sales": "Penjualan", "jenis": ""},
                  color_discrete_map={"Aktual": "#5B9BD5", "Uji model (16 hari terakhir)": "#A0A0A0",
                                      "Prediksi": "#F28C28"})
    fig.update_traces(selector=dict(name="Uji model (16 hari terakhir)"), line_dash="dot")
    fig.add_vline(x=akhir_data, line_dash="dash", line_color="gray")
    tampilkan(fig)
    st.caption("Garis abu-abu titik-titik: tebakan model untuk 16 hari terakhir *tanpa* melihat datanya, "
               "untuk menunjukkan seberapa dekat tebakannya dengan kenyataan.")
