"""Web Crawling & Analisis PageRank (Streamlit).

Jalankan:  streamlit run app_pagerank.py
Struktur:  app_pagerank.py + viewer/ (index.html, app.js, style.css, vendor/d3.min.js)
"""
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import streamlit.components.v1 as components
from bs4 import BeautifulSoup
from scipy.sparse import csr_matrix

st.set_page_config(page_title="Web Crawler & PageRank", page_icon="🕸️", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
D3_CDN = "https://cdn.jsdelivr.net/npm/d3@7.9.0/dist/d3.min.js"


def find_viewer_dir():
    """Cari folder viewer (index.html, style.css, app.js) di beberapa lokasi umum."""
    candidates = [BASE_DIR / "viewer", BASE_DIR / "web-viewer",
                  BASE_DIR / "graph" / "web-viewer", BASE_DIR / "graph" / "viewer",
                  BASE_DIR.parent / "viewer", BASE_DIR.parent / "web-viewer"]
    for c in candidates:
        if all((c / f).exists() for f in ("index.html", "style.css", "app.js")):
            return c
    return None


VIEWER_DIR = find_viewer_dir()
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; PageRankCrawler/1.0; student-project)"}
SKIP_EXT = (".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".pdf", ".zip", ".rar", ".gz",
            ".mp3", ".mp4", ".avi", ".mov", ".css", ".js", ".xml", ".json", ".doc", ".docx", ".xls",
            ".xlsx", ".ppt", ".pptx", ".exe", ".dmg", ".apk", ".woff", ".woff2")
LEVEL_DOMAIN = "Domain (antarwebsite)"
LEVEL_URL = "Halaman (URL)"


# ============================================================================ URL
def normalize_url(url, strip_query=True):
    try:
        url, _ = urldefrag(url.strip())
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.netloc:
            return None
        if p.path.lower().endswith(SKIP_EXT):
            return None
        return urlunparse((p.scheme, p.netloc.lower(), p.path.rstrip("/") or "/", "",
                           "" if strip_query else p.query, ""))
    except ValueError:
        return None


def ensure_scheme(url):
    """'detik.com' -> 'https://detik.com'."""
    url = (url or "").strip()
    return url if "://" in url or not url else "https://" + url


def domain_of(url):
    """Domain dari URL. Nama tanpa skema (mis. 'en.wikipedia.org' dari file hasil level domain) dianggap host."""
    host = urlparse(url if "://" in url else "//" + url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


# ============================================================================ Crawler
def fetch_links(url, timeout, delay, strip_query):
    try:
        if delay:
            time.sleep(delay)
        r = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        if r.status_code != 200:
            return [], f"HTTP {r.status_code}"
        if "html" not in r.headers.get("Content-Type", "").lower():
            return [], "Bukan HTML"
        soup = BeautifulSoup(r.text, "html.parser")
        links = []
        for a in soup.find_all("a", href=True):
            n = normalize_url(urljoin(r.url, a["href"]), strip_query)
            if n and n != url:
                links.append(n)
        return list(dict.fromkeys(links)), "OK"
    except requests.RequestException as e:
        return [], type(e).__name__


def make_robots_checker(timeout):
    cache = {}

    def allowed(url):
        p = urlparse(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in cache:
            rp = RobotFileParser()
            try:
                r = requests.get(base + "/robots.txt", headers=HEADERS, timeout=timeout)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])
            cache[base] = rp
        return cache[base].can_fetch(HEADERS["User-Agent"], url)

    return allowed


def crawl(cfg, on_progress):
    """BFS per level. Kedalaman N = level 0..N-1 dikunjungi; tautan dari level terakhir tetap dicatat."""
    seed = normalize_url(ensure_scheme(cfg["seed"]), cfg["strip_query"])
    if not seed:
        raise ValueError("URL seed tidak valid. Gunakan format https://contoh.com")
    seed_dom = domain_of(seed)
    allowed = make_robots_checker(cfg["timeout"]) if cfg["respect_robots"] else None

    depth_of, edges, pages = {seed: 0}, set(), []
    per_domain = defaultdict(int)
    frontier, crawled = [seed], 0

    for depth in range(cfg["max_depth"]):
        batch = []
        for u in frontier:
            if crawled + len(batch) >= cfg["max_pages"]:
                break
            d = domain_of(u)
            if per_domain[d] >= cfg["max_per_domain"]:
                continue
            if allowed and not allowed(u):
                pages.append({"url": u, "depth": depth, "status": "Diblokir robots.txt", "out_links": 0})
                continue
            per_domain[d] += 1
            batch.append(u)
        if not batch:
            break

        with ThreadPoolExecutor(max_workers=cfg["workers"]) as ex:
            results = list(ex.map(lambda u: fetch_links(u, cfg["timeout"], cfg["delay"], cfg["strip_query"]), batch))

        nxt = []
        for u, (links, status) in zip(batch, results):
            crawled += 1
            links = links[: cfg["max_links"]]
            pages.append({"url": u, "depth": depth, "status": status, "out_links": len(links)})
            for v in links:
                edges.add((u, v))
                if v not in depth_of:
                    depth_of[v] = depth + 1
                    if cfg["follow_external"] or domain_of(v) == seed_dom:
                        nxt.append(v)
        frontier = nxt
        on_progress(depth + 1, cfg["max_depth"], crawled, len(edges))

    return {"source": "crawl", "seed": seed, "edges": sorted(edges), "pages": pages, "depth_of": depth_of,
            "max_depth": cfg["max_depth"]}


# ============================================================================ Upload
def parse_upload(file):
    """Terima graph_edges.csv (kolom source,target) atau graph.json (nodes/edges)."""
    name = file.name.lower()
    depth_of = {}
    if name.endswith(".json"):
        d = json.load(file)
        raw = d.get("edges") or d.get("links") or []
        edges = [(str(e["source"]), str(e["target"])) for e in raw]
        depth_of = {str(n["id"]): n["depth"] for n in d.get("nodes", []) if n.get("depth") is not None}
    else:
        df = pd.read_csv(file)
        df.columns = [c.strip().lower() for c in df.columns]
        if not {"source", "target"} <= set(df.columns):
            raise ValueError("CSV harus punya kolom 'source' dan 'target'.")
        edges = list(zip(df["source"].astype(str), df["target"].astype(str)))
    edges = sorted({(u, v) for u, v in edges if u != v})
    if not edges:
        raise ValueError("File tidak berisi edge.")
    return {"source": "upload", "seed": file.name, "edges": edges, "pages": [], "depth_of": depth_of,
            "max_depth": None}


# ============================================================================ Graph & PageRank
def build_graph(edges, level, depth_of):
    G = nx.DiGraph()
    node_depth = {}
    if level == LEVEL_DOMAIN:
        for u, v in edges:
            a, b = domain_of(u), domain_of(v)
            if a != b:
                G.add_edge(a, b)
        for url, d in depth_of.items():
            dom = domain_of(url)
            node_depth[dom] = min(d, node_depth.get(dom, d))
    else:
        G.add_edges_from(edges)
        node_depth = dict(depth_of)
    return G, node_depth


def pagerank_power(G, damping=0.85, tol=1e-10, max_iter=200):
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {u: i for i, u in enumerate(nodes)}
    src = np.array([idx[u] for u, _ in G.edges()])
    dst = np.array([idx[v] for _, v in G.edges()])
    out_deg = np.bincount(src, minlength=n).astype(float)
    M = csr_matrix((1.0 / out_deg[src], (dst, src)), shape=(n, n))
    dangling = out_deg == 0
    r = np.full(n, 1.0 / n)
    history = []
    for it in range(1, max_iter + 1):
        new = damping * (M @ r + r[dangling].sum() / n) + (1 - damping) / n
        delta = float(np.abs(new - r).sum())
        history.append(delta)
        r = new
        if delta < tol:
            break
    return dict(zip(nodes, r)), it, history


def detect_communities(G, seed=42):
    comms = sorted(nx.community.louvain_communities(G.to_undirected(), seed=seed), key=len, reverse=True)
    return {n: i for i, c in enumerate(comms) for n in c}, comms


@st.cache_data(show_spinner="Menghitung PageRank & komunitas…")
def analyze(edges, depth_items, level, damping, viewer_nodes):
    depth_of = dict(depth_items)
    G, node_depth = build_graph(edges, level, depth_of)
    if G.number_of_edges() == 0:
        return None
    pr, iters, history = pagerank_power(G, damping)
    ref = nx.pagerank(G, alpha=damping, tol=1e-10)
    max_diff = max(abs(pr[n] - ref[n]) for n in G.nodes())

    # komunitas dihitung pada subgraph yang dikirim ke viewer
    order = sorted(G.nodes(), key=lambda n: -pr[n])
    H = G.subgraph(order[:viewer_nodes]).copy()
    H.remove_nodes_from(list(nx.isolates(H)))
    comm_of, comms = detect_communities(H)

    rank = pd.DataFrame({
        "Node": list(pr), "PageRank": list(pr.values()),
        "In-degree": [G.in_degree(n) for n in pr], "Out-degree": [G.out_degree(n) for n in pr],
        "Kedalaman": [node_depth.get(n) for n in pr],
    }).sort_values("PageRank", ascending=False).reset_index(drop=True)
    rank.insert(0, "Peringkat", rank.index + 1)

    viewer = {
        "meta": {"level": level, "damping": damping, "n_nodes": H.number_of_nodes(),
                 "n_edges": H.number_of_edges()},
        "nodes": [{"id": n, "pagerank": round(float(pr[n]), 8), "in_degree": H.in_degree(n),
                   "out_degree": H.out_degree(n), "community": comm_of[n], "depth": node_depth.get(n)}
                  for n in sorted(H.nodes(), key=lambda n: -pr[n])],
        "edges": [{"source": u, "target": v} for u, v in H.edges()],
    }
    return {"rank": rank, "iters": iters, "history": history, "max_diff": max_diff,
            "n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(),
            "density": nx.density(G), "viewer": viewer, "edge_list": list(G.edges())}


# ============================================================================ Viewer (HTML/CSS/JS tertanam)
@st.cache_resource
def viewer_assets():
    names = {"html": "index.html", "css": "style.css", "js": "app.js"}
    assets = {k: (VIEWER_DIR / v).read_text(encoding="utf-8") for k, v in names.items()}
    d3_file = VIEWER_DIR / "vendor" / "d3.min.js"
    assets["d3"] = d3_file.read_text(encoding="utf-8") if d3_file.exists() else None   # None -> pakai CDN
    return assets


def build_viewer_html(data):
    a = viewer_assets()
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = a["html"]
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>{a['css']}</style>")
    d3_tag = f"<script>{a['d3']}</script>" if a["d3"] else f'<script src="{D3_CDN}"></script>'
    html = html.replace('<script src="vendor/d3.min.js"></script>', d3_tag)
    html = html.replace('<script src="app.js"></script>',
                        f"<script>window.__GRAPH_DATA__={payload};</script><script>{a['js']}</script>")
    return html


# ============================================================================ UI
st.title("🕸️ Web Crawling & Analisis PageRank")
st.caption("Crawl tautan antarwebsite, bentuk graph, lalu hitung website yang paling berpengaruh dengan PageRank.")

if VIEWER_DIR is None:
    st.error("Folder viewer tidak ditemukan. Pastikan folder yang berisi `index.html`, `style.css`, dan `app.js` "
             "ada di repository (misalnya `viewer/` atau `graph/web-viewer/`) dan sudah di-push ke GitHub.")
    st.stop()
if "__GRAPH_DATA__" not in (VIEWER_DIR / "app.js").read_text(encoding="utf-8"):
    st.error(f"File viewer di `{VIEWER_DIR.relative_to(BASE_DIR)}` adalah versi lama. Ganti `index.html`, `app.js`, "
             "dan `style.css` dengan versi terbaru lalu push ulang.")
    st.stop()

with st.sidebar:
    st.header("📥 Sumber data")
    mode = st.radio("Pilih sumber", ["Crawl website baru", "Unggah hasil (CSV / JSON)"], label_visibility="collapsed")

    if mode == "Crawl website baru":
        st.caption("Masukkan link website di kolom pada halaman utama.")
        max_depth = st.slider("Kedalaman crawling", 1, 4, 2,
                              help="1 = hanya halaman seed. 2 = ditambah halaman yang ditautkan seed, dst. "
                                   "Makin dalam, graph makin besar dan kompleks.")
        max_pages = st.number_input("Maks halaman dikunjungi", 5, 1000, 60, step=5)
        max_links = st.number_input("Maks tautan per halaman", 5, 200, 30, step=5)
        max_per_domain = st.number_input("Maks halaman per domain", 1, 200, 20)
        follow_external = st.checkbox("Ikuti tautan ke domain lain", True)
        strip_query = st.checkbox("Abaikan query string (?a=b)", True)
        respect_robots = st.checkbox("Patuhi robots.txt", True)
        with st.expander("Lanjutan"):
            workers = st.slider("Thread paralel", 1, 16, 8)
            timeout = st.slider("Timeout (detik)", 3, 30, 8)
            delay = st.slider("Jeda per request (detik)", 0.0, 2.0, 0.0, 0.1)
        uploaded = None
    else:
        uploaded = st.file_uploader("graph_edges.csv atau graph.json", type=["csv", "json"])
        st.caption("CSV wajib berkolom `source` dan `target` (hasil notebook).")

    st.header("📐 PageRank & tampilan")
    level = st.radio("Level node graph", [LEVEL_DOMAIN, LEVEL_URL],
                     help="Untuk file unggahan, pilih level yang sesuai dengan isi file. "
                          "Data domain tetap aman dipakai dengan 'Halaman (URL)'.")
    damping = st.slider("Damping factor (d)", 0.50, 0.99, 0.85, 0.01)
    viewer_nodes = st.slider("Maks node dikirim ke viewer", 50, 1500, 400, 50,
                             help="Node dengan PageRank tertinggi. Viewer punya slider sendiri untuk menyaring lagi.")

# ---- input link di halaman utama
run, seed = False, ""
if mode == "Crawl website baru":
    st.markdown("##### 1. Masukkan link website")
    with st.form("crawl_form", border=False):
        c_in, c_btn = st.columns([5, 1])
        seed = c_in.text_input("Link website", "https://id.wikipedia.org/wiki/PageRank",
                               placeholder="https://contoh.com  atau  contoh.com", label_visibility="collapsed")
        run = c_btn.form_submit_button("🚀 Mulai analisis", type="primary", use_container_width=True)

# ---- ambil / simpan hasil ke session_state
if run:
    cfg = dict(seed=seed, max_depth=max_depth, max_pages=int(max_pages), max_links=int(max_links),
               max_per_domain=int(max_per_domain), follow_external=follow_external, strip_query=strip_query,
               respect_robots=respect_robots, workers=workers, timeout=timeout, delay=delay)
    with st.status("Menelusuri website dan mengekstraksi tautan…", expanded=True) as status:
        def on_progress(done, total, crawled, n_edges):
            st.write(f"Level {done}/{total} selesai · {crawled} halaman dikunjungi · {n_edges} tautan ditemukan")

        try:
            st.session_state["result"] = crawl(cfg, on_progress)
            r = st.session_state["result"]
            status.update(label=f"Crawling selesai: {len(r['pages'])} halaman, {len(r['edges'])} tautan",
                          state="complete", expanded=False)
        except ValueError as e:
            status.update(label="Crawling gagal", state="error")
            st.error(str(e))

if uploaded is not None:
    key = (uploaded.name, uploaded.size)
    if st.session_state.get("upload_key") != key:
        try:
            st.session_state["result"] = parse_upload(uploaded)
            st.session_state["upload_key"] = key
        except Exception as e:  # noqa: BLE001
            st.error(f"Gagal membaca file: {e}")

result = st.session_state.get("result")
if not result:
    st.info("Masukkan link website di atas lalu klik **Mulai analisis**. Atur kedalaman crawling di sidebar.")
    st.stop()

# ---- analisis
res = analyze(tuple(result["edges"]), tuple(sorted(result["depth_of"].items())), level, damping, viewer_nodes)
if res is None:
    st.warning("Tidak ada tautan antar node. Coba naikkan kedalaman, aktifkan 'Ikuti tautan ke domain lain', "
               "atau ganti level ke Halaman (URL).")
    if result["pages"]:
        st.dataframe(pd.DataFrame(result["pages"]))
    st.stop()

rank = res["rank"]
pages_df = pd.DataFrame(result["pages"])
ok_pages = int((pages_df["status"] == "OK").sum()) if len(pages_df) else 0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Node", f"{res['n_nodes']:,}")
c2.metric("Edge (tautan)", f"{res['n_edges']:,}")
c3.metric("Halaman di-crawl", f"{ok_pages}/{len(pages_df)}" if len(pages_df) else "-")
c4.metric("Kepadatan graph", f"{res['density']:.4f}")
c5.metric("Iterasi PageRank", res["iters"])

top = rank.iloc[0]
noun = "website" if level == LEVEL_DOMAIN else "halaman"
others = ", ".join(f"**{r.Node}**" for r in rank.iloc[1:3].itertuples())
st.success(f"🏆 **Kesimpulan:** {noun} dengan tingkat kepentingan tertinggi adalah **{top['Node']}** "
           f"(PageRank {top['PageRank']:.5f}), dirujuk oleh {int(top['In-degree'])} {noun} lain. "
           + (f"Disusul {others}." if others else ""))
if res["n_nodes"] < 8:
    st.info("Graph masih sangat kecil. Naikkan kedalaman crawling, aktifkan 'Ikuti tautan ke domain lain', "
            "atau naikkan batas halaman agar hubungan antarwebsite lebih lengkap.")

tab_graph, tab_rank, tab_data, tab_info = st.tabs(["🕸️ Graph", "🏅 Ranking", "🗂️ Data", "📖 Penjelasan"])

with tab_graph:
    st.caption("Viewer interaktif: seret node, scroll untuk zoom, klik node untuk menyorot tetangganya. "
               "Atur **Jarak antar node** di panel kiri viewer agar node tidak berdempetan.")
    components.html(build_viewer_html(res["viewer"]), height=860, scrolling=False)

with tab_rank:
    left, right = st.columns([3, 2])
    with left:
        st.dataframe(rank, hide_index=True, height=560,
                     column_config={"PageRank": st.column_config.NumberColumn(format="%.6f")})
        st.download_button("⬇️ Unduh ranking (CSV)", rank.to_csv(index=False).encode(), "pagerank_ranking.csv", "text/csv")
    with right:
        fig = px.bar(rank.head(15).iloc[::-1], x="PageRank", y="Node", orientation="h",
                     color="PageRank", color_continuous_scale="Viridis", title="Top 15 PageRank")
        fig.update_layout(height=560, coloraxis_showscale=False, yaxis_title=None)
        st.plotly_chart(fig)

with tab_data:
    edge_df = pd.DataFrame(res["edge_list"], columns=["source", "target"])
    d1, d2, d3 = st.columns(3)
    d1.download_button("⬇️ graph_edges.csv", edge_df.to_csv(index=False).encode(), "graph_edges.csv", "text/csv")
    d2.download_button("⬇️ graph.json (untuk web viewer)", json.dumps(res["viewer"], ensure_ascii=False).encode(),
                       "graph.json", "application/json")
    if len(pages_df):
        d3.download_button("⬇️ crawl_log.csv", pages_df.to_csv(index=False).encode(), "crawl_log.csv", "text/csv")
        st.subheader("Halaman yang dikunjungi")
        st.dataframe(pages_df, hide_index=True)
    st.subheader("Edge list")
    st.dataframe(edge_df, hide_index=True)

with tab_info:
    depth_txt = result["max_depth"] if result["max_depth"] is not None else "-"
    st.markdown(f"""
**Alur sistem**
1. **Crawling (BFS):** dari seed, ambil semua tag `<a href>`, normalisasi URL, lalu kunjungi tautan baru level demi level (kedalaman **{depth_txt}**).
2. **Graph berarah:** tiap tautan A → B menjadi edge. Pada level *Domain*, URL digabung per domain dan tautan internal dibuang.
3. **PageRank:** `PR(j) = (1 − d)/N + d · Σ PR(i)/Out(i)` untuk semua i yang menaut ke j, dengan d = **{damping}**.
   Node tanpa tautan keluar (dangling) membagi skornya merata ke semua node. Iterasi berhenti saat perubahan total < 1e-10.
4. **Komunitas:** dideteksi dengan algoritma Louvain dan dipakai untuk mewarnai graph.

**Validasi:** selisih maksimum dengan `networkx.pagerank` = `{res['max_diff']:.2e}`.

**Tentang kedalaman:** jumlah halaman tumbuh eksponensial terhadap kedalaman. Batas halaman, tautan per halaman,
dan halaman per domain menjaga agar crawling tetap cepat. Hormati kebijakan situs target (robots.txt).
""")
    st.line_chart(pd.DataFrame({"Delta konvergensi": res["history"]}))
