# Web Graph Explorer

Viewer HTML/CSS/JavaScript (D3 + Canvas) yang membaca `graph.json` hasil notebook.
Tidak perlu internet atau Python saat menampilkan (D3 sudah ada di `vendor/`).

## Menjalankan
```bash
cd web-viewer
python -m http.server 8000      # buka http://localhost:8000
```
Atau buka `index.html` langsung, lalu seret `graph.json` ke halaman (atau klik **Buka graph.json**).
File `graph.json` yang ada sekarang hanya **data contoh (dummy)**. Timpa dengan hasil notebook (sel 11).
Untuk file lain: `http://localhost:8000/?data=nama_file.json`.

## Format graph.json
```json
{"meta":  {"seed": "...", "level": "domain", "damping": 0.85, "max_depth": 2},
 "nodes": [{"id": "contoh.com", "pagerank": 0.0123, "in_degree": 5, "out_degree": 3, "community": 0, "depth": 1}],
 "edges": [{"source": "a.com", "target": "b.com"}]}
```
`meta`, `in_degree`, `out_degree`, `community`, dan `depth` bersifat opsional.

## Fitur
Zoom/geser, seret node, hover detail, klik node untuk menyorot tetangga + panel tautan masuk/keluar,
cari node, filter komunitas, jumlah node teratas, ukuran/garis/label, panah arah, tema gelap/terang, simpan PNG.

## Deploy
Folder ini statis: bisa langsung di-host di GitHub Pages, Netlify, atau Streamlit (`st.components.v1.html`).
