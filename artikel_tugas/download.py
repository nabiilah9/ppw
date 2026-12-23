#!/usr/bin/env python3
"""
Download PDF artikel dari hasil_gabungan.csv (open access saja, via DOI).

Sumber PDF (berurutan):
  1. Unpaywall  (https://unpaywall.org)  -> butuh email, gratis
  2. OpenAlex   (https://openalex.org)   -> gratis, juga dipakai untuk cari lewat
                                            judul bila DOI kosong

Pemakaian:
    pip install requests pandas
    python download_pdf.py hasil_gabungan.csv --email anda@email.com

Hasil:
    pdfs/                  -> file PDF yang berhasil diunduh
    laporan_download.csv   -> status tiap artikel (berhasil / tidak ada PDF OA / gagal)
"""
import argparse
import re
import time
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd
import requests

HEADERS = {"User-Agent": "pdf-downloader/1.0 (academic use)"}
TIMEOUT = 40


def safe_name(row) -> str:
    first_author = str(row.get("authors", "") or "").split(";")[0].split(",")[0].strip()
    title = re.sub(r"[^A-Za-z0-9]+", "_", str(row.get("title", "")))[:60].strip("_")
    year = str(row.get("year", "") or "").split(".")[0]
    first_author = re.sub(r"[^A-Za-z0-9]+", "", first_author)
    return f"{year}_{first_author}_{title}.pdf".strip("_")


def get_json(url, params=None):
    try:
        r = requests.get(url, params=params, headers=HEADERS, timeout=TIMEOUT)
        if r.status_code == 200:
            return r.json()
    except requests.RequestException:
        pass
    return None


def pdf_from_unpaywall(doi, email):
    data = get_json(f"https://api.unpaywall.org/v2/{doi}", {"email": email})
    if not data or not data.get("is_oa"):
        return None
    locs = [data.get("best_oa_location")] + (data.get("oa_locations") or [])
    for loc in locs:
        if loc and loc.get("url_for_pdf"):
            return loc["url_for_pdf"]
    return None


def pdf_from_openalex(doi=None, title=None, email=None):
    params = {"mailto": email} if email else {}
    work = None
    if doi:
        work = get_json(f"https://api.openalex.org/works/doi:{doi}", params)
    elif title:
        data = get_json(
            "https://api.openalex.org/works",
            {**params, "search": title, "per-page": 3},
        )
        for w in (data or {}).get("results", []):
            sim = SequenceMatcher(None, title.lower(), (w.get("title") or "").lower()).ratio()
            if sim > 0.9:  # pastikan judulnya benar-benar sama
                work = w
                break
    if not work:
        return None, None
    found_doi = (work.get("doi") or "").replace("https://doi.org/", "") or None
    locs = [work.get("best_oa_location")] + (work.get("locations") or [])
    for loc in locs:
        if loc and loc.get("pdf_url"):
            return loc["pdf_url"], found_doi
    return None, found_doi


def download(url, path: Path) -> bool:
    try:
        with requests.get(url, headers=HEADERS, timeout=TIMEOUT, stream=True) as r:
            if r.status_code != 200:
                return False
            first = next(r.iter_content(chunk_size=1024), b"")
            if not first.startswith(b"%PDF"):  # bukan PDF asli (mis. halaman HTML)
                return False
            with open(path, "wb") as f:
                f.write(first)
                for chunk in r.iter_content(chunk_size=1 << 15):
                    f.write(chunk)
        return True
    except requests.RequestException:
        if path.exists():
            path.unlink()
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--email", required=True, help="email Anda (wajib untuk Unpaywall)")
    ap.add_argument("--out", default="pdfs")
    ap.add_argument("--report", default="laporan_download.csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, dtype=str).fillna("")
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    rows = []

    for i, row in df.iterrows():
        title = row["title"]
        doi = row["doi"].strip().lower().replace("https://doi.org/", "")
        fname = safe_name(row)
        path = out / fname
        print(f"[{i + 1}/{len(df)}] {title[:70]}")

        status, url = "", ""
        if path.exists():
            status = "sudah ada"
        else:
            if doi:
                url = pdf_from_unpaywall(doi, args.email)
            if not url:
                url, found = pdf_from_openalex(doi=doi or None, title=None if doi else title,
                                               email=args.email)
                doi = doi or (found or "")
            if not url:
                status = "tidak ada PDF open access"
            elif download(url, path):
                status = "berhasil"
            else:
                status = "gagal unduh"
            time.sleep(1)  # sopan ke server

        print(f"    -> {status}")
        rows.append({
            "title": title,
            "doi": doi,
            "link_doi": f"https://doi.org/{doi}" if doi else "",
            "status": status,
            "pdf_url": url or "",
            "file": fname if path.exists() else "",
        })

    rep = pd.DataFrame(rows)
    rep.to_csv(args.report, index=False)
    print("\nRingkasan:")
    print(rep["status"].value_counts().to_string())
    print(f"\nLaporan: {args.report}  |  PDF: {out}/")


if __name__ == "__main__":
    main()
