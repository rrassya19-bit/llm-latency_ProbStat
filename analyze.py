#!/usr/bin/env python
"""analyze.py - Analisis bootstrap waktu respons layanan LLM (Gemini vs Groq).

Rencana analisis DIKUNCI sebelum seluruh data terkumpul:
  * Data dipakai: session_id >= 1, is_warmup == 0, success == 1.
  * Metrik utama: total_s. Metrik sekunder: ttft_s.
  * Statistik: median dan persentil ke-95 (interpolasi linear, default numpy), plus rata-rata
    sebagai pembanding terhadap selang t klasik.
  * Bootstrap persentil, B = 10.000 (kepekaan: 1.000 dan 20.000), seed tetap; pembanding BCa.
  * Selisih antar-layanan (Gemini - Groq): resampel independen per layanan.
  * Klasik: selang t rata-rata, selang Welch selisih rata-rata, uji Shapiro-Wilk.
  * Asumsi: autokorelasi lag-1 (urutan waktu), korelasi Spearman dengan jumlah token, median per sesi.
TAMBAHAN (ditetapkan SETELAH melihat data sesi 1-2, karena median per sesi berbeda jauh): analisis berpasangan per
percobaan (session_id, trial_idx), sebab kedua layanan dipanggil bergantian dalam percobaan yang sama sehingga berbagi
kondisi jaringan/waktu. Laporkan sebagai analisis tambahan (post hoc), bukan bagian dari rencana awal.
Skrip ini hanya MEMBACA data; tidak memanggil API dan tidak membaca .env.

Pemakaian:  python analyze.py [--data data/raw/measurements.csv] [--out results] [--seed 301]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

ROOT = Path(__file__).resolve().parent
SERVICES = ("gemini", "groq")
NAMA = {"gemini": "Gemini", "groq": "Groq"}
WARNA = {"gemini": "#1f77b4", "groq": "#d95f02"}
GARIS = {"gemini": "-", "groq": "--"}
B_MAIN = 10_000
B_SENS = (1_000, 20_000)
METRICS = ("total_s", "ttft_s")
PRIMARY = "total_s"
LABEL = {"total_s": "waktu respons total", "ttft_s": "waktu token pertama (TTFT)"}
REQUIRED = ["timestamp_utc", "session_id", "service", "model_id_returned", "ttft_s", "total_s",
            "output_tokens", "finish_reason", "success", "error_type", "is_warmup"]


# ----------------------------------------------------------------------------- utilitas
def seed_rng(seed: int, key: str) -> np.random.Generator:
    """RNG independen per tugas; hasil tidak bergantung pada urutan eksekusi."""
    return np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.isoformat()
    return o


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    return f"{v:.3e}" if (v != 0 and abs(v) < 1e-3) else f"{v:.4f}"


def md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append(fmt(v))
            else:
                cells.append("" if pd.isna(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- data
def load_and_select(path: Path):
    if not path.exists():
        raise SystemExit(f"File data tidak ditemukan: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"Kolom wajib tidak ada di CSV: {missing}")
    for c in ("session_id", "is_warmup", "success"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("ttft_s", "total_s", "output_tokens", "thinking_tokens", "reasoning_tokens"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ts"] = pd.to_datetime(df["timestamp_utc"], utc=True, format="ISO8601", errors="coerce")
    df["wib"] = df["ts"] + pd.Timedelta(hours=7)          # WIB = UTC+7 (tanpa bergantung pada database zona waktu)

    summ = {"baris_total": int(len(df))}
    real = df["session_id"] >= 1
    summ["dikeluarkan_sesi_uji_atau_pilot"] = int((~real).sum())
    warm = real & (df["is_warmup"] == 1)
    summ["dikeluarkan_pemanasan"] = int(warm.sum())
    cand = real & (df["is_warmup"] == 0)
    failed = cand & (df["success"] != 1)
    summ["dikeluarkan_gagal"] = int(failed.sum())
    summ["gagal_per_layanan_dan_jenis"] = {
        f"{s}|{e or 'tanpa_keterangan'}": int(n)
        for (s, e), n in df[failed].groupby(["service", "error_type"]).size().items()
    }
    valid = df[cand & (df["success"] == 1)].copy()
    summ["baris_valid"] = int(len(valid))
    summ["valid_per_layanan"] = {s: int((valid["service"] == s).sum()) for s in SERVICES}
    summ["valid_per_sesi_layanan"] = {
        f"sesi{int(k[0])}|{k[1]}": int(n) for k, n in valid.groupby(["session_id", "service"]).size().items()
    }
    summ["attempt_per_layanan"] = {s: int((df[cand]["service"] == s).sum()) for s in SERVICES}
    summ["model_id_dikembalikan"] = {s: sorted(valid.loc[valid["service"] == s, "model_id_returned"].unique().tolist()) for s in SERVICES}
    summ["finish_reason"] = {s: valid.loc[valid["service"] == s, "finish_reason"].value_counts().to_dict() for s in SERVICES}
    summ["sesi_dipakai"] = sorted(int(x) for x in valid["session_id"].unique())
    for s in SERVICES:
        if summ["valid_per_layanan"][s] == 0:
            raise SystemExit(f"Tidak ada data valid untuk layanan '{s}' (sesi >= 1). Jalankan sesi pengumpulan dulu.")
    return df, valid.sort_values("ts").reset_index(drop=True), summ


# ----------------------------------------------------------------------------- statistik
def pt(x, stat):
    return float({"median": np.median(x), "p95": np.percentile(x, 95), "mean": np.mean(x)}[stat])


STAT_AX1 = {"median": lambda a: np.median(a, axis=1), "p95": lambda a: np.percentile(a, 95, axis=1), "mean": lambda a: a.mean(axis=1)}


def p95_axis(a, axis=-1):
    return np.percentile(a, 95, axis=axis)


BCA_FN = {"median": np.median, "p95": p95_axis, "mean": np.mean}


def boot_dist(x, stat, B, rng, chunk=2000):
    n = len(x)
    out = np.empty(B)
    for s in range(0, B, chunk):
        m = min(chunk, B - s)
        out[s:s + m] = STAT_AX1[stat](x[rng.integers(0, n, size=(m, n))])
    return out


def diff_dist(x1, x2, stat, B, rng, chunk=2000):
    n1, n2 = len(x1), len(x2)
    out = np.empty(B)
    for s in range(0, B, chunk):
        m = min(chunk, B - s)
        out[s:s + m] = STAT_AX1[stat](x1[rng.integers(0, n1, size=(m, n1))]) - STAT_AX1[stat](x2[rng.integers(0, n2, size=(m, n2))])
    return out


def pct_ci(d):
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi)


def bca_ci(x, stat, B, seed, key):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stats.bootstrap((x,), BCA_FN[stat], n_resamples=B, confidence_level=0.95,
                                  method="BCa", random_state=seed_rng(seed, key))
        return float(res.confidence_interval.low), float(res.confidence_interval.high), ""
    except Exception as e:                                   # data konstan/terlalu sedikit
        return float("nan"), float("nan"), type(e).__name__


def describe(x):
    n = len(x)
    q1, med, q3, p90, p95 = np.percentile(x, [25, 50, 75, 90, 95])
    return dict(n=n, rata_rata=float(np.mean(x)), sd=float(np.std(x, ddof=1)) if n > 1 else np.nan,
                min=float(np.min(x)), q1=float(q1), median=float(med), q3=float(q3), p90=float(p90),
                p95=float(p95), maks=float(np.max(x)), iqr=float(q3 - q1),
                kemiringan=float(stats.skew(x, bias=False)) if n > 2 else np.nan)


def t_ci(x):
    n = len(x)
    m = float(np.mean(x))
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    tc = stats.t.ppf(0.975, n - 1)
    return m, m - tc * se, m + tc * se


def welch(x1, x2):
    n1, n2 = len(x1), len(x2)
    v1, v2 = np.var(x1, ddof=1), np.var(x2, ddof=1)
    se = np.sqrt(v1 / n1 + v2 / n2)
    df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    d = float(np.mean(x1) - np.mean(x2))
    tc = stats.t.ppf(0.975, df)
    tstat = d / se
    return d, d - tc * se, d + tc * se, float(2 * stats.t.sf(abs(tstat), df)), float(df)


def lag1(x):
    if len(x) < 4 or np.std(x) == 0:
        return float("nan")
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def paired_analysis(valid, metric, seed):
    """Selisih/rasio per percobaan (Gemini - Groq) pada pasangan (session_id, trial_idx) yang keduanya valid."""
    ser = {}
    for sv in SERVICES:
        sub = valid.loc[valid["service"] == sv].dropna(subset=[metric]).drop_duplicates(["session_id", "trial_idx"])
        ser[sv] = sub.set_index(["session_id", "trial_idx"])[metric]
    both = ser["gemini"].index.intersection(ser["groq"].index)
    cols = ["statistik", "n_pasangan", "estimasi", "batas_bawah", "batas_atas", "memuat_acuan", "acuan"]
    if len(both) < 5:
        return pd.DataFrame(columns=cols)
    g, q = ser["gemini"].loc[both].to_numpy(float), ser["groq"].loc[both].to_numpy(float)
    items = [("median selisih (Gemini - Groq)", g - q, np.median, 0.0), ("rata-rata selisih (Gemini - Groq)", g - q, np.mean, 0.0),
             ("median rasio (Gemini / Groq)", g / q, np.median, 1.0), ("proporsi pasangan: Gemini lebih lambat", (g > q).astype(float), np.mean, 0.5)]
    rows = []
    for name, v, fn, ref in items:
        rng = seed_rng(seed, f"{metric}|paired|{name}")
        idx = rng.integers(0, len(v), size=(B_MAIN, len(v)))
        d = fn(v[idx], axis=1)
        lo, hi = pct_ci(d)
        rows.append(dict(statistik=name, n_pasangan=len(v), estimasi=float(fn(v)), batas_bawah=lo, batas_atas=hi,
                         memuat_acuan=bool(lo <= ref <= hi), acuan=ref))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- analisis per metrik
def analyze_metric(valid, metric, seed):
    data = {}
    for s in SERVICES:
        v = valid.loc[valid["service"] == s, metric].dropna().to_numpy(dtype=float)
        if len(v) < 2:
            raise SystemExit(f"Data {metric} untuk {s} terlalu sedikit (n={len(v)}).")
        data[s] = v
    out = {}
    out["deskriptif"] = pd.DataFrame([dict(layanan=NAMA[s], **describe(data[s])) for s in SERVICES])

    rows = []
    boots = {}
    for s in SERVICES:
        x = data[s]
        for stat in ("median", "p95", "mean"):
            est = pt(x, stat)
            Bs = (B_MAIN,) + B_SENS if stat != "mean" else (B_MAIN,)
            for B in Bs:
                d = boot_dist(x, stat, B, seed_rng(seed, f"{metric}|{s}|{stat}|{B}"))
                lo, hi = pct_ci(d)
                if B == B_MAIN:
                    boots[(s, stat)] = (d, lo, hi)
                rows.append(dict(layanan=NAMA[s], statistik=stat, metode="bootstrap persentil", B=B, estimasi=est,
                                 batas_bawah=lo, batas_atas=hi, lebar=hi - lo, se_bootstrap=float(np.std(d, ddof=1)), catatan=""))
            lo, hi, err = bca_ci(x, stat, B_MAIN, seed, f"{metric}|{s}|{stat}|bca")
            rows.append(dict(layanan=NAMA[s], statistik=stat, metode="bootstrap BCa", B=B_MAIN, estimasi=est,
                             batas_bawah=lo, batas_atas=hi, lebar=hi - lo, se_bootstrap=np.nan, catatan=err))
        m, lo, hi = t_ci(x)
        rows.append(dict(layanan=NAMA[s], statistik="mean", metode="selang t klasik", B=np.nan, estimasi=m,
                         batas_bawah=lo, batas_atas=hi, lebar=hi - lo, se_bootstrap=np.nan, catatan=""))
    out["selang"] = pd.DataFrame(rows).astype({"B": "Int64"})

    drows, ddist = [], {}
    g, q = data["gemini"], data["groq"]
    for stat in ("median", "p95", "mean"):
        d = diff_dist(g, q, stat, B_MAIN, seed_rng(seed, f"{metric}|diff|{stat}"))
        lo, hi = pct_ci(d)
        ddist[stat] = (d, lo, hi)
        drows.append(dict(statistik=stat, metode="bootstrap persentil (Gemini - Groq)", B=B_MAIN, selisih=pt(g, stat) - pt(q, stat),
                          batas_bawah=lo, batas_atas=hi, memuat_nol=bool(lo <= 0 <= hi), nilai_p=np.nan, db=np.nan))
    dm, lo, hi, p, df_ = welch(g, q)
    drows.append(dict(statistik="mean", metode="Welch klasik (Gemini - Groq)", B=np.nan, selisih=dm, batas_bawah=lo,
                      batas_atas=hi, memuat_nol=bool(lo <= 0 <= hi), nilai_p=p, db=df_))
    out["selisih"] = pd.DataFrame(drows).astype({"B": "Int64"})

    arows = []
    for s in SERVICES:
        sub = valid.loc[valid["service"] == s].dropna(subset=[metric]).sort_values("ts")
        x = sub[metric].to_numpy(dtype=float)
        W, pW = stats.shapiro(x) if len(x) >= 3 and np.std(x) > 0 else (np.nan, np.nan)
        tok = sub[["output_tokens", metric]].dropna()
        if len(tok) >= 3 and tok["output_tokens"].nunique() > 1 and tok[metric].nunique() > 1:
            rho, prho = stats.spearmanr(tok["output_tokens"], tok[metric])
        else:
            rho, prho = np.nan, np.nan
        arows.append(dict(layanan=NAMA[s], n=len(x), shapiro_W=float(W), shapiro_p=float(pW), autokorelasi_lag1=lag1(x),
                          ambang_kasar_1_96_per_akar_n=float(1.96 / np.sqrt(len(x))), n_token=len(tok),
                          spearman_rho_token=float(rho), spearman_p=float(prho)))
    out["asumsi"] = pd.DataFrame(arows)

    srows = []
    for s in SERVICES:
        sub = valid.loc[valid["service"] == s].dropna(subset=[metric])
        for sid, grp in sub.groupby("session_id"):
            v = grp[metric].to_numpy(dtype=float)
            srows.append(dict(layanan=NAMA[s], sesi=int(sid), mulai_WIB=grp["wib"].min().strftime("%Y-%m-%d %H:%M"), n=len(v),
                              median=float(np.median(v)), rata_rata=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else np.nan,
                              p95=float(np.percentile(v, 95))))
    out["per_sesi"] = pd.DataFrame(srows)
    out["berpasangan"] = paired_analysis(valid, metric, seed)
    out["_data"], out["_boots"], out["_ddist"] = data, boots, ddist
    return out


# ----------------------------------------------------------------------------- grafik
def style():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                         "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "axes.linewidth": 0.6, "figure.dpi": 100})


def save(fig, path):
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def make_figures(valid, res, figdir: Path):
    style()
    figdir.mkdir(parents=True, exist_ok=True)
    data, boots, ddist = res["_data"], res["_boots"], res["_ddist"]
    allv = np.concatenate([data[s] for s in SERVICES])
    paths = []

    # 1. histogram + median/p95
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    bins = np.histogram_bin_edges(allv, bins=30)
    for s in SERVICES:
        ax.hist(data[s], bins=bins, color=WARNA[s], alpha=0.55, edgecolor="white", linewidth=0.3)
        ax.axvline(np.median(data[s]), color=WARNA[s], ls="-", lw=1.2)
        ax.axvline(np.percentile(data[s], 95), color=WARNA[s], ls=":", lw=1.4)
    ax.set_xlabel("Waktu respons total (detik)")
    ax.set_ylabel("Frekuensi")
    ax.legend(handles=[Patch(color=WARNA["gemini"], alpha=.55, label="Gemini"), Patch(color=WARNA["groq"], alpha=.55, label="Groq"),
                       Line2D([0], [0], color="k", ls="-", lw=1.2, label="Median"), Line2D([0], [0], color="k", ls=":", lw=1.4, label="Persentil ke-95")],
              frameon=False, loc="upper right")
    p = figdir / "fig1_histogram.png"; save(fig, p); paths.append(p)

    # 2. boxplot
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.boxplot([data[s] for s in SERVICES], tick_labels=[NAMA[s] for s in SERVICES], showmeans=True, widths=0.5,
               meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="k", markersize=3),
               flierprops=dict(marker="o", markersize=2.5, alpha=.6), medianprops=dict(color="k"))
    ax.set_ylabel("Waktu respons total (detik)")
    p = figdir / "fig2_boxplot.png"; save(fig, p); paths.append(p)

    # 3. deret waktu per layanan (dua panel)
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.4), sharex=False)
    for ax, s in zip(axes, SERVICES):
        sub = valid.loc[valid["service"] == s].dropna(subset=[PRIMARY]).sort_values("ts").reset_index(drop=True)
        ax.plot(np.arange(1, len(sub) + 1), sub[PRIMARY], color=WARNA[s], lw=0.6, marker="o", ms=1.8)
        ses = sub["session_id"].to_numpy()
        for i in range(1, len(sub)):
            if ses[i] != ses[i - 1]:
                ax.axvline(i + 0.5, color="gray", ls=":", lw=0.7)
        ax.set_title(NAMA[s], loc="left", pad=2)
        ax.set_ylabel("Total (detik)")
    axes[-1].set_xlabel("Urutan pengukuran valid")
    p = figdir / "fig3_deret_waktu.png"; save(fig, p); paths.append(p)

    # 4. distribusi bootstrap median
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for s in SERVICES:
        d, lo, hi = boots[(s, "median")]
        ax.hist(d, bins=50, color=WARNA[s], alpha=0.55, edgecolor="white", linewidth=0.2)
        ax.axvline(lo, color=WARNA[s], ls="--", lw=1.0); ax.axvline(hi, color=WARNA[s], ls="--", lw=1.0)
    ax.set_xlabel("Median hasil resampel bootstrap (detik)")
    ax.set_ylabel("Frekuensi")
    ax.legend(handles=[Patch(color=WARNA["gemini"], alpha=.55, label="Gemini"), Patch(color=WARNA["groq"], alpha=.55, label="Groq"),
                       Line2D([0], [0], color="k", ls="--", lw=1.0, label="Batas selang 95%")], frameon=False)
    p = figdir / "fig4_bootstrap_median.png"; save(fig, p); paths.append(p)

    # 5. perbandingan selang bootstrap vs klasik
    sel = res["selang"]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    items = []
    for s in SERVICES:
        for stat, met, lab in (("median", "bootstrap persentil", "median, bootstrap"), ("mean", "bootstrap persentil", "rata-rata, bootstrap"),
                               ("mean", "selang t klasik", "rata-rata, selang t")):
            r = sel[(sel["layanan"] == NAMA[s]) & (sel["statistik"] == stat) & (sel["metode"] == met) & ((sel["B"] == B_MAIN) | sel["B"].isna())].iloc[0]
            items.append((f"{NAMA[s]}: {lab}", r, s))
    for i, (lab, r, s) in enumerate(items[::-1]):
        ax.errorbar(r["estimasi"], i, xerr=[[r["estimasi"] - r["batas_bawah"]], [r["batas_atas"] - r["estimasi"]]], fmt="o", ms=3,
                    color=WARNA[s], capsize=2, lw=1.0)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([it[0] for it in items[::-1]])
    ax.set_xlabel("Waktu respons total (detik)")
    p = figdir / "fig5_perbandingan_selang.png"; save(fig, p); paths.append(p)

    # 6. selisih median
    d, lo, hi = ddist["median"]
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    ax.hist(d, bins=50, color="gray", alpha=0.7, edgecolor="white", linewidth=0.2)
    ax.axvline(0, color="k", lw=1.0)
    ax.axvline(lo, color="k", ls="--", lw=1.0); ax.axvline(hi, color="k", ls="--", lw=1.0)
    ax.set_xlabel("Selisih median Gemini - Groq (detik)"); ax.set_ylabel("Frekuensi")
    ax.legend(handles=[Line2D([0], [0], color="k", lw=1.0, label="Nol"), Line2D([0], [0], color="k", ls="--", lw=1.0, label="Batas selang 95%")], frameon=False)
    p = figdir / "fig6_selisih_median.png"; save(fig, p); paths.append(p)
    return paths


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "measurements.csv"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--seed", type=int, default=301)
    a = ap.parse_args()
    out = Path(a.out); tabdir = out / "tables"; figdir = out / "figures"
    tabdir.mkdir(parents=True, exist_ok=True)

    raw, valid, dsum = load_and_select(Path(a.data))
    print("=== RINGKASAN DATA ===")
    print(json.dumps(clean(dsum), indent=2, ensure_ascii=False))
    nv = dsum["valid_per_layanan"]
    warn = []
    if min(nv.values()) < 30:
        warn.append(f"Data valid sedikit (n per layanan: {nv}); persentil ke-95 tidak stabil.")
    if max(nv.values()) > 1.1 * min(nv.values()):
        warn.append(f"Jumlah data valid kedua layanan berbeda >10% ({nv}).")
    for s in SERVICES:
        if len(dsum["model_id_dikembalikan"][s]) > 1:
            warn.append(f"Lebih dari satu ID model dikembalikan untuk {s}: {dsum['model_id_dikembalikan'][s]}")
        trunc = [k for k in dsum["finish_reason"][s] if "MAX" in str(k).upper() or str(k).lower() == "length"]
        if trunc:
            warn.append(f"Ada jawaban terpotong pada {s}: {trunc}")
    for w in warn:
        print("PERINGATAN:", w)

    results = {"ringkasan_data": dsum, "peringatan": warn, "seed": a.seed, "B_utama": B_MAIN, "B_kepekaan": list(B_SENS)}
    pd.DataFrame([{"kunci": k, "nilai": json.dumps(clean(v), ensure_ascii=False)} for k, v in dsum.items()]).to_csv(tabdir / "ringkasan_data.csv", index=False)
    md = ["# Ringkasan analisis (otomatis, tanpa interpretasi)", "",
          f"Seed: {a.seed}. Bootstrap persentil B={B_MAIN} (kepekaan {B_SENS}). Persentil dihitung dengan interpolasi linear (default numpy).",
          f"Selisih dihitung sebagai Gemini - Groq. Satuan: detik.", "", "## Data", "```", json.dumps(clean(dsum), indent=2, ensure_ascii=False), "```", ""]
    if warn:
        md += ["## Peringatan"] + [f"- {w}" for w in warn] + [""]
    primary_res = None
    for metric in METRICS:
        r = analyze_metric(valid, metric, a.seed)
        if metric == PRIMARY:
            primary_res = r
        results[metric] = {k: v.to_dict("records") for k, v in r.items() if isinstance(v, pd.DataFrame)}
        for k, v in r.items():
            if isinstance(v, pd.DataFrame):
                v.to_csv(tabdir / f"{k}_{metric}.csv", index=False, float_format="%.6g")
        print(f"\n=== {metric.upper()} ({LABEL[metric]}) ===")
        md += [f"## {metric} ({LABEL[metric]})", ""]
        for k, title in (("deskriptif", "Statistik deskriptif"), ("selang", "Selang kepercayaan 95%"), ("selisih", "Selisih Gemini - Groq"),
                         ("asumsi", "Pemeriksaan asumsi"), ("per_sesi", "Per sesi"),
                         ("berpasangan", "Analisis berpasangan per percobaan (TAMBAHAN post hoc; acuan: 0 untuk selisih, 1 untuk rasio, 0.5 untuk proporsi)")):
            print(f"\n-- {title}")
            print(r[k].to_string(index=False, float_format=fmt))
            md += [f"### {title}", "", md_table(r[k]), ""]
    paths = make_figures(valid, primary_res, figdir)
    (out / "results.json").write_text(json.dumps(clean(results), indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "ANALYSIS_SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print("\nSelesai. Keluaran:", out.resolve())
    print("Grafik:", ", ".join(p.name for p in paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())