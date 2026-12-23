# -*- coding: utf-8 -*-
"""Logika inti: crawling Detik, pecah kalimat, tokenisasi TF-IDF, TextRank."""
import re
import time

import numpy as np
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
}
KATEGORI = {
    "finance": {"base": "https://finance.detik.com", "domain": "finance.detik.com"},
    "sport": {"base": "https://sport.detik.com", "domain": "sport.detik.com"},
}

STOPWORDS = set("""
yang dan di ke dari untuk pada dengan dalam ini itu atau juga akan telah sudah
adalah ada oleh karena sebagai bahwa para saat ketika serta agar sehingga
tidak tak bukan lebih sangat hanya masih dapat bisa harus mereka kami kita
dia ia saya anda nya pun lah kah tersebut yaitu yakni antara atas bawah
setelah sebelum sedang sedangkan namun tetapi tapi jika kalau bila maka
sampai hingga setiap semua seluruh banyak beberapa berbagai lain lainnya
dua tiga satu per sebuah seorang ujar kata katanya mengatakan
""".split())

SINGKATAN = ("rp", "dr", "drs", "prof", "no", "tbk", "pt", "ir", "h", "hj", "st", "jl",
             "dkk", "dsb", "dll", "yth", "mr", "vs", "sdr", "u", "a", "b", "c")


# ------------------------------------------------------------------ crawling
def ambil_link_artikel(base, domain, n, max_halaman=8):
    links = []
    pola = re.compile(r"^https://" + re.escape(domain) + r"/.+/d-\d+/")
    for page in range(1, max_halaman + 1):
        try:
            r = requests.get(f"{base}/indeks?page={page}", headers=HEADERS, timeout=20)
            r.raise_for_status()
        except Exception:
            continue
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.select("a[href]"):
            href = a["href"].split("?")[0]
            if pola.match(href) and href not in links:
                links.append(href)
        if len(links) >= n * 2:
            break
        time.sleep(0.5)
    return links


def bersihkan_teks(teks):
    teks = re.sub(r"ADVERTISEMENT", " ", teks)
    teks = re.sub(r"SCROLL TO CONTINUE WITH CONTENT", " ", teks)
    teks = re.sub(r"Baca juga\s*:?.*?(?=[A-Z][a-z]+ [a-z])", " ", teks)
    teks = re.sub(r"\((?:[a-z]{2,4}/){1,3}[a-z]{2,4}\)\s*$", " ", teks)
    teks = re.sub(r"^\s*[A-Z][A-Za-z ]+ -\s+", "", teks)
    return re.sub(r"\s+", " ", teks).strip()


def ambil_artikel(url):
    try:
        r = requests.get(url + "?single=1", headers=HEADERS, timeout=20)
        r.raise_for_status()
    except Exception:
        return None
    soup = BeautifulSoup(r.text, "html.parser")
    judul = soup.select_one("h1.detail__title")
    body = soup.select_one("div.detail__body-text")
    if not judul or not body:
        return None
    for t in body.select("table, script, style, .staticdetail_container, .parallaxindetail, "
                         ".detail__body-tag, .sisip_embed_sosmed, .lihatjg, .linksisip, "
                         ".video-wrap, .ads-wrap"):
        t.decompose()
    paragraf = [p.get_text(" ", strip=True) for p in body.find_all("p")]
    teks = bersihkan_teks(" ".join(paragraf) if paragraf else body.get_text(" ", strip=True))
    if len(teks) < 200:
        return None
    return {"judul": judul.get_text(" ", strip=True), "url": url, "teks": teks}


def crawl_kategori(nama, n=25, progress=None, workers=6):
    """Ambil n artikel per kategori. Artikel diunduh paralel (urutan tetap sesuai indeks)."""
    from concurrent.futures import ThreadPoolExecutor

    cfg = KATEGORI[nama]
    links = ambil_link_artikel(cfg["base"], cfg["domain"], n)
    hasil, pos = [], 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        while len(hasil) < n and pos < len(links):
            butuh = n - len(hasil)
            batch = links[pos:pos + butuh + 5]      # sedikit cadangan jika ada yang gagal diparse
            pos += len(batch)
            for art in ex.map(ambil_artikel, batch):
                if art and len(hasil) < n:
                    art["kategori"] = nama
                    hasil.append(art)
                    if progress:
                        progress(len(hasil), n, art["judul"])
    return hasil


# ------------------------------------------------------------------ NLP
def pecah_kalimat(teks, min_kata=5):
    bagian = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"“‘\'])', teks)
    hasil = []
    for b in bagian:
        if hasil and hasil[-1].endswith(".") and hasil[-1].split():
            if hasil[-1].rstrip(".").split()[-1].lower() in SINGKATAN:
                hasil[-1] += " " + b
                continue
        hasil.append(b.strip())
    return [k for k in hasil if len(k.split()) >= min_kata]


def tokenisasi(teks):
    teks = re.sub(r"[^a-z\s]", " ", teks.lower())
    return [t for t in teks.split() if len(t) > 2 and t not in STOPWORDS]


def textrank(W, d=0.85, max_iter=100, tol=1e-6):
    """WS(i) = (1-d) + d * sum_j (w_ji / sum_k w_jk) * WS(j). Return (skor, riwayat_delta)."""
    n = W.shape[0]
    skor = np.ones(n)
    out = W.sum(axis=1)
    P = np.divide(W, out[:, None], out=np.zeros_like(W, dtype=float), where=out[:, None] > 0)
    riwayat = []
    for _ in range(max_iter):
        baru = (1 - d) + d * (P.T @ skor)
        delta = float(np.abs(baru - skor).sum())
        riwayat.append(delta)
        skor = baru
        if delta < tol:
            break
    return skor, riwayat
