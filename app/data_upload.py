"""
Fungsi-fungsi untuk membaca data penjualan milik pengguna (CSV/Excel)
dan mengubahnya ke format standar yang dipakai dashboard:

    date | sales | family | store_nbr | city | type | onpromotion

Kolom wajib hanya tanggal dan nilai penjualan. Kolom lain opsional;
kalau tidak ada, bagian dashboard yang membutuhkannya disembunyikan.
"""

import io

import pandas as pd

# Nama-nama kolom yang sering dipakai, untuk menebak otomatis (huruf kecil semua)
TEBAKAN = {
    "date": ["tanggal", "tgl", "date", "order date", "tanggal transaksi", "waktu",
             "tanggal pesanan", "created at", "order_date"],
    "sales": ["total", "penjualan", "sales", "omzet", "omset", "pendapatan", "revenue",
              "amount", "total harga", "total penjualan", "subtotal", "nominal"],
    "family": ["kategori", "produk", "nama produk", "category", "product", "item",
               "family", "jenis", "menu"],
    "store_nbr": ["toko", "cabang", "store", "outlet", "branch", "store_nbr", "lokasi"],
}
LABEL = {
    "date": "Kolom tanggal",
    "sales": "Kolom nilai penjualan",
    "family": "Kolom produk / kategori",
    "store_nbr": "Kolom toko / cabang",
}
TIDAK_ADA = "(tidak ada)"


def baca_file(nama: str, isi: bytes) -> pd.DataFrame:
    """Baca CSV (pemisah koma atau titik koma) atau Excel."""
    if nama.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(isi))
    # sep=None + engine python: pandas menebak sendiri pemisahnya (, atau ;)
    return pd.read_csv(io.BytesIO(isi), sep=None, engine="python")


def tebak_kolom(kolom: list[str], jenis: str) -> str:
    """Cari kolom yang namanya paling cocok, mis. 'Tanggal Transaksi' untuk jenis 'date'."""
    rapi = {k: k.strip().lower() for k in kolom}
    for kandidat in TEBAKAN[jenis]:                       # 1) nama persis sama
        for asli, r in rapi.items():
            if r == kandidat:
                return asli
    for kandidat in TEBAKAN[jenis]:                       # 2) nama mengandung kata kunci
        for asli, r in rapi.items():
            if kandidat in r:
                return asli
    return TIDAK_ADA


def bersihkan_angka(s: pd.Series) -> pd.Series:
    """Ubah 'Rp 25.000' / '1.250.000,50' / '25,000' menjadi angka."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.replace(r"[^\d,.\-]", "", regex=True)
    # Format Indonesia: titik = ribuan, koma = desimal
    format_indo = (t.str.fullmatch(r"-?\d{1,3}(\.\d{3})+(,\d+)?")
                   | t.str.fullmatch(r"-?\d+,\d{1,2}"))
    if format_indo.mean() > 0.5:
        t = t.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        t = t.str.replace(",", "", regex=False)
    return pd.to_numeric(t, errors="coerce")


def ke_format_standar(raw: pd.DataFrame, pilihan: dict) -> tuple[pd.DataFrame, list[str]]:
    """Ubah data mentah ke format standar. Mengembalikan (data, daftar_peringatan)."""
    catatan = []
    tanggal = pd.to_datetime(raw[pilihan["date"]], errors="coerce", dayfirst=True,
                             format="mixed").dt.normalize()
    nilai = bersihkan_angka(raw[pilihan["sales"]])

    data = pd.DataFrame({"date": tanggal, "sales": nilai})
    for jenis, default in [("family", "Semua produk"), ("store_nbr", "Toko utama")]:
        kol = pilihan.get(jenis, TIDAK_ADA)
        data[jenis] = (raw[kol].astype(str).str.strip() if kol != TIDAK_ADA else default)

    gagal_tgl = data["date"].isna().mean()
    gagal_nilai = data["sales"].isna().mean()
    if gagal_tgl > 0:
        catatan.append(f"{gagal_tgl:.0%} baris dilewati karena tanggalnya tidak terbaca.")
    if gagal_nilai > 0:
        catatan.append(f"{gagal_nilai:.0%} baris dilewati karena nilai penjualannya bukan angka.")
    data = data.dropna(subset=["date", "sales"])

    # Data per transaksi (banyak baris per hari) dijumlahkan jadi per hari-toko-produk
    data = (data.groupby(["date", "store_nbr", "family"], as_index=False)["sales"].sum())
    data["city"] = "-"
    data["type"] = "-"
    data["onpromotion"] = 0
    for kolom in ["family", "store_nbr", "city", "type"]:
        data[kolom] = data[kolom].astype("category")
    return data, catatan


def template_csv() -> bytes:
    """Contoh format paling sederhana untuk diunduh pengguna."""
    contoh = pd.DataFrame({
        "Tanggal": ["01/07/2026", "01/07/2026", "02/07/2026"],
        "Produk": ["Kopi Susu", "Roti Bakar", "Kopi Susu"],
        "Cabang": ["Cabang A", "Cabang A", "Cabang B"],
        "Total": [25000, 18000, 50000],
    })
    return contoh.to_csv(index=False).encode("utf-8")
