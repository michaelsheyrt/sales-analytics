"""
Forecasting penjualan per kategori untuk 16 hari ke depan (LightGBM).

Pendekatan sama dengan notebook 02_forecasting.ipynb:
- target: log1p(penjualan harian per kategori)
- semua fitur masa lalu minimal 16 hari ke belakang (= HORIZON), jadi
  satu model bisa langsung memprediksi hari ke-1 s/d ke-16 tanpa data leakage
- akurasi diukur dengan backtest: latih tanpa 16 hari terakhir, lalu tebak 16 hari itu

Fitur dihitung dalam bentuk tabel lebar (tanggal x kategori) supaya cepat.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

HORIZON = 16
MIN_HARI = 120              # data minimal supaya model punya cukup contoh untuk belajar
LAG = [16, 21, 28, 35]
ROLL = [7, 28, 91]


def wape(y, yhat) -> float:
    total = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / total) if total else float("nan")


def siapkan_harian(data: pd.DataFrame) -> pd.DataFrame:
    """Penjualan + promo harian per kategori, dengan semua tanggal lengkap (yang kosong = 0)."""
    harian = (data.groupby(["date", "family"], observed=True)
                  .agg(sales=("sales", "sum"), onpromotion=("onpromotion", "sum")))
    tanggal = pd.date_range(data["date"].min(), data["date"].max())
    kategori = harian.index.get_level_values("family").unique()
    idx = pd.MultiIndex.from_product([tanggal, kategori], names=["date", "family"])
    harian = harian.reindex(idx, fill_value=0).reset_index()
    harian["family"] = harian["family"].astype(str)
    return harian


def _fitur(harian: pd.DataFrame, libur: set, pakai_lag_tahunan: bool) -> pd.DataFrame:
    """Bangun fitur. `harian` boleh berisi baris masa depan (sales = NaN)."""
    y = np.log1p(harian.pivot(index="date", columns="family", values="sales"))
    promo = harian.pivot(index="date", columns="family", values="onpromotion")

    kolom = {"y": y, "onpromotion": promo}
    for lag in LAG + ([364] if pakai_lag_tahunan else []):
        kolom[f"lag_{lag}"] = y.shift(lag)
    kolom["rata_hari_sama_4mg"] = sum(y.shift(l) for l in (21, 28, 35, 42)) / 4
    geser = y.shift(HORIZON)
    for w in ROLL:
        kolom[f"rata_{w}hr"] = geser.rolling(w, min_periods=1).mean()

    d = pd.concat(kolom, axis=1).stack(level=1, future_stack=True).reset_index()
    d = d.rename(columns={"level_1": "family"}) if "level_1" in d.columns else d
    tgl = d["date"].dt
    d["hari"] = tgl.day_of_week
    d["tanggal"] = tgl.day
    d["bulan"] = tgl.month
    d["libur"] = d["date"].isin(libur).astype(int)
    sejak = np.where(tgl.day >= 15, tgl.day - 15, tgl.day)
    d["hari_sejak_gajian"] = np.where(tgl.is_month_end, 0, sejak)
    d["family"] = d["family"].astype(str).astype("category")
    return d


def _nama_fitur(d: pd.DataFrame) -> list[str]:
    return [c for c in d.columns if c not in ("date", "y")]


def _params(n_baris: int) -> dict:
    return dict(objective="regression", learning_rate=0.05, num_leaves=31,
                min_data_in_leaf=20 if n_baris > 5000 else 5,
                bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8,
                verbose=-1, num_threads=2)


def _latih(d: pd.DataFrame, fitur: list[str], sampai: pd.Timestamp):
    """Latih dengan data sampai `sampai`; 16 hari terakhirnya dipakai untuk early stopping."""
    tr = d[(d["date"] <= sampai) & d["rata_hari_sama_4mg"].notna() & d["y"].notna()]
    batas = sampai - pd.Timedelta(days=HORIZON)
    fit, es = tr[tr["date"] <= batas], tr[tr["date"] > batas]
    params = _params(len(fit))
    d_fit = lgb.Dataset(fit[fitur], fit["y"])
    d_es = lgb.Dataset(es[fitur], es["y"], reference=d_fit)
    model = lgb.train(params, d_fit, num_boost_round=2000, valid_sets=[d_es],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
    return model, tr, params


def jalankan(harian: pd.DataFrame, libur: set | None = None,
             promo_masa_depan: pd.DataFrame | None = None) -> dict:
    """Backtest 16 hari terakhir + prediksi 16 hari setelah data terakhir.

    promo_masa_depan: kolom date, family, onpromotion (kalau jadwal promo sudah diketahui).
    """
    libur = libur or set()
    akhir = harian["date"].max()
    jumlah_hari = harian["date"].nunique()
    if jumlah_hari < MIN_HARI:
        raise ValueError(f"Data baru {jumlah_hari} hari. Prediksi butuh minimal {MIN_HARI} hari data.")
    pakai_lag_tahunan = jumlah_hari >= 364 + 90

    # Tambahkan 16 hari masa depan (penjualan belum diketahui = NaN)
    kategori = harian["family"].unique()
    depan = pd.MultiIndex.from_product(
        [pd.date_range(akhir + pd.Timedelta(days=1), periods=HORIZON), kategori],
        names=["date", "family"]).to_frame(index=False)
    depan["sales"] = np.nan
    depan["onpromotion"] = 0
    if promo_masa_depan is not None and not promo_masa_depan.empty:
        promo = promo_masa_depan.assign(family=promo_masa_depan["family"].astype(str))
        depan = depan.drop(columns="onpromotion").merge(
            promo[["date", "family", "onpromotion"]], on=["date", "family"], how="left")
        depan["onpromotion"] = depan["onpromotion"].fillna(0)
    lengkap = pd.concat([harian, depan], ignore_index=True)

    d = _fitur(lengkap, libur, pakai_lag_tahunan)
    fitur = _nama_fitur(d)

    # 1) Backtest: pura-pura belum tahu 16 hari terakhir
    cutoff = akhir - pd.Timedelta(days=HORIZON)
    model_bt, _, _ = _latih(d, fitur, cutoff)
    uji = d[(d["date"] > cutoff) & (d["date"] <= akhir)].copy()
    uji["prediksi"] = np.clip(np.expm1(model_bt.predict(uji[fitur],
                                                        num_iteration=model_bt.best_iteration)), 0, None)
    uji["aktual"] = np.expm1(uji["y"])
    minggu_lalu = d[(d["date"] > cutoff - pd.Timedelta(days=7)) & (d["date"] <= cutoff)]
    minggu_lalu = (minggu_lalu.assign(baseline=np.expm1(minggu_lalu["y"]))
                   [["family", "hari", "baseline"]])
    uji = uji.merge(minggu_lalu, on=["family", "hari"], how="left")
    uji["selisih"] = (uji["aktual"] - uji["prediksi"]).abs()
    per_kat = uji.groupby("family", observed=True).agg(aktual=("aktual", "sum"),
                                                       selisih=("selisih", "sum"))
    per_kat["wape"] = per_kat["selisih"] / per_kat["aktual"].replace(0, np.nan)

    # 2) Model final: dilatih dengan SEMUA data, jumlah pohon mengikuti hasil backtest
    tr = d[d["y"].notna() & d["rata_hari_sama_4mg"].notna()]
    params = _params(len(tr))
    model = lgb.train(params, lgb.Dataset(tr[fitur], tr["y"]),
                      num_boost_round=max(model_bt.best_iteration, 50))
    masa_depan = d[d["date"] > akhir].copy()
    masa_depan["prediksi"] = np.clip(np.expm1(model.predict(masa_depan[fitur])), 0, None)

    return {
        "prediksi": masa_depan[["date", "family", "prediksi"]],
        "backtest": uji[["date", "family", "aktual", "prediksi", "baseline"]],
        "wape_model": wape(uji["aktual"], uji["prediksi"]),
        "wape_baseline": wape(uji["aktual"], uji["baseline"]),
        "wape_per_kategori": per_kat["wape"],
        "pakai_lag_tahunan": pakai_lag_tahunan,
    }
