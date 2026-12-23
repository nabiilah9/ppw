# =============================================================================
# kueri.py — Kueri pencarian SLR (dibaca otomatis oleh slr_fetch.py)
# VERSI BARU: kata kunci dari file "Kata Kunci baru.txt"
#   (Sentinel-2 / cloud removal & DL / metode tradisional / akurasi / pertanian)
# =============================================================================

TAHUN_MULAI = 2016
TAHUN_AKHIR = 2026

# --- Scopus: lima kelompok kata kunci digabung AND, dicari di Judul-Abstrak-Kata kunci ---
SCOPUS = (
    'TITLE-ABS-KEY('
    '("Sentinel-2" OR "multispectral imagery" OR "optical satellite data" OR "agricultural fields") '
    'AND ("cloud removal" OR "cloud reconstruction" OR "gap-filling" OR "deep learning" '
    'OR "CNN" OR "GAN" OR "Transformer") '
    'AND ("traditional methods" OR "cloud masking" OR "without cloud removal" '
    'OR "statistical methods") '
    'AND ("classification accuracy" OR "Overall Accuracy" OR "OA" OR "F1-Score" '
    'OR "Kappa coefficient" OR "performance improvement") '
    'AND ("agricultural land cover classification" OR "crop type mapping" '
    'OR "precision agriculture" OR "remote sensing")) '
    'AND (DOCTYPE(ar) OR DOCTYPE(cp)) AND LANGUAGE(english)'
)

# --- Web of Science (TS = Topic) ---
WOS = (
    'TS=("Sentinel-2" OR "multispectral imagery" OR "optical satellite data" OR "agricultural fields") '
    'AND TS=("cloud removal" OR "cloud reconstruction" OR "gap-filling" OR "deep learning" '
    'OR CNN OR GAN OR Transformer) '
    'AND TS=("traditional methods" OR "cloud masking" OR "without cloud removal" '
    'OR "statistical methods") '
    'AND TS=("classification accuracy" OR "Overall Accuracy" OR OA OR "F1-Score" '
    'OR "Kappa coefficient" OR "performance improvement") '
    'AND TS=("agricultural land cover classification" OR "crop type mapping" '
    'OR "precision agriculture" OR "remote sensing")'
)

# --- ScienceDirect: hanya field "title" dan "qs" (isi lengkap), masing-masing maks 250 karakter.
#     Lima kelompok TIDAK muat dalam 2 field, jadi dipecah menjadi 2 kueri pelengkap
#     (hasil keduanya digabung, duplikat dihapus otomatis). Laporkan ini di bagian Metode.
SCIENCEDIRECT = [
    {   # Kueri 1: judul memuat topik pertanian/penginderaan jauh; isi memuat awan + DL + akurasi
        "title": (
            '"crop type mapping" OR "land cover classification" OR "precision agriculture" '
            'OR "remote sensing" OR "Sentinel-2" OR "multispectral" OR "agricultural"'
        ),
        "qs": (
            '("cloud removal" OR "cloud reconstruction" OR "gap-filling" OR "cloud masking") AND '
            '("deep learning" OR CNN OR GAN OR Transformer) AND '
            '("classification accuracy" OR "Overall Accuracy" OR "Kappa coefficient")'
        ),
    },
    {   # Kueri 2: judul memuat awan/rekonstruksi; isi memuat Sentinel-2 + pertanian + akurasi
        "title": (
            '"cloud removal" OR "cloud reconstruction" OR "cloud masking" OR "cloud-free" '
            'OR "gap-filling" OR "cloud cover"'
        ),
        "qs": (
            '("Sentinel-2" OR "multispectral imagery") AND '
            '("crop type mapping" OR "agricultural land cover classification" OR "precision agriculture") AND '
            '("classification accuracy" OR "Overall Accuracy" OR "F1-Score" OR "Kappa coefficient")'
        ),
    },
]
