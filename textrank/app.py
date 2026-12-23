# -*- coding: utf-8 -*-
"""
Detik Finance & Sport - Graf Kalimat · TF-IDF · TextRank (Streamlit)
Jalankan:  streamlit run app.py
"""
import json

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import pipeline as pl

st.set_page_config(page_title="Detik TextRank Explorer", page_icon="🕸️", layout="wide")

# Parameter tetap (satu-satunya pengaturan yang bisa diubah pengguna adalah filter kemiripan)
DAMPING = 0.85
MIN_KATA = 5
TOPK = 3
JUMLAH_PER_KATEGORI = 25

# ====================================================================== warna
PALET = ["#38bdf8", "#818cf8", "#c084fc", "#f472b6", "#fb923c"]   # rendah -> tinggi


def _rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def lerp(c1, c2, t):
    t = float(np.clip(t, 0, 1))
    a, b = _rgb(c1), _rgb(c2)
    return "#%02x%02x%02x" % tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3))


def warna_skor(t):
    t = float(np.clip(t, 0, 1)) * (len(PALET) - 1)
    i = min(int(t), len(PALET) - 2)
    return lerp(PALET[i], PALET[i + 1], t - i)


# ====================================================================== graf interaktif
TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<script src="https://cdn.jsdelivr.net/npm/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
  html,body{margin:0;height:100%;background:transparent;font-family:system-ui,-apple-system,Segoe UI,sans-serif}
  #wrap{position:relative;height:__H__px;border-radius:14px;overflow:hidden;border:1px solid #263248;
        background:radial-gradient(circle at 28% 18%,#1b2740 0%,#0b1020 72%)}
  #net{position:absolute;inset:0}
  .legend{position:absolute;left:12px;bottom:10px;z-index:5;font-size:11px;line-height:1.5;color:#cbd5e1;
          background:rgba(11,16,32,.78);border:1px solid #263248;padding:8px 11px;border-radius:10px}
  .bar{width:150px;height:8px;border-radius:4px;margin:3px 0 4px;background:linear-gradient(90deg,__GRAD__)}
  .row{display:flex;justify-content:space-between;color:#94a3b8;font-size:10px}
  .hint{position:absolute;right:12px;top:10px;z-index:5;font-size:11px;color:#7c8aa5}
  .empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;z-index:4;
         color:#94a3b8;font-size:13px;pointer-events:none;text-align:center;padding:0 30px}
  div.vis-tooltip{position:absolute;background:#f8fafc;border:1px solid #cbd5e1;border-radius:10px;
         padding:9px 11px;box-shadow:0 8px 28px rgba(0,0,0,.45);pointer-events:none;z-index:20;
         font-family:system-ui,sans-serif}
</style></head>
<body>
<div id="wrap">
  <div id="net"></div>
  <div class="hint">scroll = zoom · drag = geser/tarik node · klik node = sorot koneksi</div>
  <div class="legend">
    <div><b>Skor TextRank</b></div>
    <div class="bar"></div>
    <div class="row"><span>rendah</span><span>tinggi</span></div>
    <div>★ emas = kalimat ringkasan · → panah menuju skor lebih tinggi</div>
    <div>angka pada garis = cosine similarity</div>
  </div>
  <div class="empty" id="empty" style="display:none">Tidak ada edge dengan similarity di atas filter.<br>Turunkan filter di sidebar untuk melihat hubungan antar kalimat.</div>
</div>
<script>
const D = __DATA__;
const el = (tag, txt, css) => { const e = document.createElement(tag);
  if (txt !== undefined) e.textContent = txt; if (css) e.style.cssText = css; return e; };
const rgba = (hex, a) => { const v = parseInt(hex.slice(1), 16);
  return 'rgba(' + (v >> 16 & 255) + ',' + (v >> 8 & 255) + ',' + (v & 255) + ',' + a + ')'; };

function tipNode(n) {
  const d = el('div', undefined, 'max-width:340px;white-space:normal;font:12px/1.45 system-ui,sans-serif;color:#0f172a');
  d.appendChild(el('div', (n.star ? '★ ' : '') + 'S' + n.idx + '  ·  peringkat #' + n.rank, 'font-weight:700;font-size:13px'));
  d.appendChild(el('div', 'TextRank ' + n.score.toFixed(3) + '  ·  ' + n.deg + ' tetangga', 'color:#475569;margin:2px 0 6px'));
  d.appendChild(el('div', n.text));
  return d;
}
function tipEdge(e) {
  const d = el('div', undefined, 'font:12px/1.45 system-ui,sans-serif;color:#0f172a');
  d.appendChild(el('div', 'S' + e.a + '  ↔  S' + e.b, 'font-weight:700'));
  d.appendChild(el('div', 'Cosine similarity = ' + e.w.toFixed(4), 'color:#475569'));
  return d;
}
function nodeStyle(n, on) {
  return { id: n.id,
    color: { background: on ? n.color : rgba(n.color, .16), border: on ? n.border : rgba(n.border, .16),
             highlight: { background: n.color, border: '#ffffff' }, hover: { background: n.color, border: '#ffffff' } },
    font: { color: on ? '#f1f5f9' : 'rgba(241,245,249,.20)', size: 13, strokeWidth: 3, strokeColor: '#0b1020' } };
}
function edgeStyle(e, on) {
  return { id: e.id,
    color: { color: on ? e.color : 'rgba(100,116,139,.12)', highlight: '#fde047', hover: '#fde047' },
    font: { color: on ? '#e2e8f0' : 'rgba(0,0,0,0)', background: on ? 'rgba(11,16,32,.90)' : 'rgba(0,0,0,0)',
            size: 11, strokeWidth: 0, align: 'middle' } };
}

const nodes = new vis.DataSet(D.nodes.map(n => Object.assign(nodeStyle(n, true),
  { label: n.label, size: n.size, borderWidth: n.star ? 4 : 2, title: tipNode(n) })));
const edges = new vis.DataSet(D.edges.map(e => Object.assign(edgeStyle(e, true),
  { from: e.from, to: e.to, label: e.label, width: e.width, title: tipEdge(e),
    arrows: { to: { enabled: true, scaleFactor: 0.75, type: 'arrow' } } })));

const options = {
  nodes: { shape: 'dot', shadow: { enabled: true, color: 'rgba(0,0,0,.5)', size: 14, x: 0, y: 4 } },
  edges: { smooth: { enabled: true, type: 'continuous', roundness: 0.4 }, selectionWidth: 1.5,
           hoverWidth: 1.2, arrowStrikethrough: false },
  interaction: { hover: true, tooltipDelay: 60, keyboard: true, zoomView: true, dragView: true },
  physics: { solver: 'forceAtlas2Based',
             forceAtlas2Based: { gravitationalConstant: -90, centralGravity: 0.012, springLength: 150,
                                 springConstant: 0.06, damping: 0.55, avoidOverlap: 0.6 },
             stabilization: { iterations: 220, fit: true } }
};
const network = new vis.Network(document.getElementById('net'), { nodes: nodes, edges: edges }, options);

// bekukan fisika setelah stabil (hemat CPU, terutama bila banyak graf dalam satu halaman)
const freeze = () => { try { network.setOptions({ physics: { enabled: false } }); } catch (e) {} };
network.once('stabilizationIterationsDone', () => { freeze(); network.fit({ animation: false }); });
setTimeout(freeze, 6000);

function focusNode(id) {
  const keepN = new Set(network.getConnectedNodes(id)); keepN.add(id);
  const keepE = new Set(network.getConnectedEdges(id));
  nodes.update(D.nodes.map(n => nodeStyle(n, keepN.has(n.id))));
  edges.update(D.edges.map(e => edgeStyle(e, keepE.has(e.id))));
}
function resetAll() {
  nodes.update(D.nodes.map(n => nodeStyle(n, true)));
  edges.update(D.edges.map(e => edgeStyle(e, true)));
}
network.on('click', p => {
  if (p.nodes.length) focusNode(p.nodes[0]);
  else if (!p.edges.length) resetAll();
});
window.addEventListener('resize', () => { network.redraw(); network.fit({ animation: false }); });
if (D.edges.length === 0) document.getElementById('empty').style.display = 'flex';
</script></body></html>
"""


def buat_graf_html(W, skor, kalimat, tinggi=540):
    n = len(W)
    smin, smax = float(skor.min()), float(skor.max())
    rng = (smax - smin) if smax > smin else 1.0
    deg = (W > 0).sum(axis=1)
    rank = (-skor).argsort(kind="stable").argsort() + 1
    ada_edge = bool((W > 0).any())

    nodes = []
    for i in range(n):
        norm = (skor[i] - smin) / rng if ada_edge else 0.0
        warna = warna_skor(norm)
        star = bool(ada_edge and rank[i] <= TOPK)
        nodes.append({"id": i, "idx": i, "label": f"S{i}\n{skor[i]:.2f}", "size": round(17 + 30 * norm, 1),
                      "color": warna, "border": "#fde047" if star else lerp(warna, "#ffffff", 0.55),
                      "star": star, "rank": int(rank[i]), "score": float(skor[i]),
                      "deg": int(deg[i]), "text": kalimat[i]})

    wmax = float(W.max()) if W.max() > 0 else 1.0
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            w = float(W[i, j])
            if w <= 0:
                continue
            src, dst = (i, j) if skor[i] <= skor[j] else (j, i)     # panah menuju skor lebih tinggi
            t = w / wmax
            edges.append({"id": len(edges), "from": src, "to": dst, "a": i, "b": j, "w": w,
                          "label": f"{w:.2f}", "width": round(1.2 + 5 * t, 2),
                          "color": lerp("#475569", "#7dd3fc", t)})

    data = json.dumps({"nodes": nodes, "edges": edges}, ensure_ascii=False).replace("</", "<\\/")
    grad = ",".join(PALET)
    return (TEMPLATE.replace("__DATA__", data).replace("__H__", str(tinggi)).replace("__GRAD__", grad))


def tampil_html(html, tinggi):
    """Tampilkan HTML interaktif; kompatibel dengan Streamlit baru (st.iframe) maupun lama."""
    if hasattr(st, "iframe"):
        st.iframe(html, height=tinggi)
    else:
        components.html(html, height=tinggi, scrolling=False)


# ====================================================================== data & NLP
@st.cache_data(ttl=3600, show_spinner="⏳ Crawling 25 berita Detik Finance + 25 berita Detik Sport (±1 menit)...")
def crawl_semua(n=JUMLAH_PER_KATEGORI):
    hasil = []
    for nama in ("finance", "sport"):
        hasil += pl.crawl_kategori(nama, n)
    return pd.DataFrame(hasil)


@st.cache_data(show_spinner=False)
def proses_kalimat(df_art: pd.DataFrame, min_kata: int):
    baris = []
    for doc_id, a in enumerate(df_art.itertuples()):
        for k_idx, k in enumerate(pl.pecah_kalimat(a.teks, min_kata)):
            baris.append({"doc_id": doc_id, "kategori": a.kategori, "judul": a.judul,
                          "kalimat_ke": k_idx, "kalimat": k})
    df = pd.DataFrame(baris)
    df.insert(0, "sent_id", range(len(df)))
    return df


@st.cache_data(show_spinner=False)
def hitung_tfidf(kalimat: tuple):
    vec = TfidfVectorizer(tokenizer=pl.tokenisasi, lowercase=False, token_pattern=None)
    X = vec.fit_transform(list(kalimat))
    return X, vec.get_feature_names_out(), vec.idf_


def top_terms(X, vocab, i, k=6):
    row = X[i].toarray().ravel()
    idx = row.argsort()[::-1][:k]
    return ", ".join(f"{vocab[j]} ({row[j]:.2f})" for j in idx if row[j] > 0)


# ====================================================================== sidebar (HANYA filter)
st.sidebar.title("🎚️ Filter")
thr = st.sidebar.slider("Skor kemiripan minimum", 0.0, 1.0, 0.20, 0.01,
                        help="Edge dengan cosine similarity di bawah nilai ini dihapus dari graf. "
                             "Skor TextRank dihitung ulang dari graf yang tersisa.")
st.sidebar.caption(f"Edge dengan similarity **< {thr:.2f}** dihapus dari semua graf.")

# ====================================================================== sumber data
st.title("🕸️ Graf Kalimat Detik — TF-IDF · Similarity · TextRank")

df_art = crawl_semua()
if df_art is None or len(df_art) == 0:
    st.error("Crawling gagal atau diblokir oleh server Detik. Coba lagi beberapa saat.")
    if st.button("🔄 Coba crawl lagi"):
        crawl_semua.clear()
        st.rerun()
    st.stop()

df_art = df_art.reset_index(drop=True)
if "url" not in df_art.columns:
    df_art["url"] = "-"
df_art["url"] = df_art["url"].fillna("-")
df_kal = proses_kalimat(df_art, MIN_KATA)
X, vocab, idf = hitung_tfidf(tuple(df_kal["kalimat"]))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Artikel", len(df_art))
c2.metric("Kalimat", len(df_kal))
c3.metric("Term TF-IDF", len(vocab))
c4.metric("Filter kemiripan", f"≥ {thr:.2f}")
cap, btn = st.columns([5, 1])
cap.caption("Sumber data: hasil crawling Detik Finance & Sport (disimpan 1 jam).")
if btn.button("🔄 Crawl ulang", width="stretch"):
    crawl_semua.clear()
    st.rerun()

# ====================================================================== hitung semua dokumen
hasil = []
for doc_id in range(len(df_art)):
    sub = df_kal[df_kal.doc_id == doc_id]
    meta = df_art.loc[doc_id]
    n = len(sub)
    r = {"doc_id": doc_id, "kategori": meta["kategori"], "judul": meta["judul"], "url": meta["url"], "n": n}
    if n >= 2:
        idx = sub.index.to_numpy()
        S = cosine_similarity(X[idx])
        np.fill_diagonal(S, 0)
        W = np.where(S >= thr, S, 0.0)
        skor, riwayat = pl.textrank(W, d=DAMPING)
        iu = np.triu_indices(n, k=1)
        n_edge = int((W[iu] > 0).sum())
        n_all = int((S[iu] > 0).sum())
        labels = [f"S{i}" for i in range(n)]
        tr = pd.DataFrame({"doc_id": doc_id, "kategori": meta["kategori"], "node": labels,
                           "textrank": skor.round(4), "jumlah_tetangga": (W > 0).sum(axis=1),
                           "kalimat": sub["kalimat"].to_numpy()})
        tr["peringkat"] = tr["textrank"].rank(ascending=False, method="first").astype(int)
        r.update(S=S, W=W, skor=skor, iters=len(riwayat), n_edge=n_edge, n_dihapus=n_all - n_edge,
                 density=n_edge / (n * (n - 1) / 2), tr=tr, kalimat=sub["kalimat"].tolist())
    hasil.append(r)
valid = [r for r in hasil if "W" in r]

# ====================================================================== tab
tabs = st.tabs(["1 · Data", "2 · Kalimat", "3 · TF-IDF", "4 · Graf & TextRank"])

# ---------------------------------------------------------------- tab 1: data
with tabs[0]:
    st.subheader(f"Seluruh berita ({len(df_art)})")
    tampil = df_art.assign(doc_id=range(len(df_art)), jumlah_karakter=df_art["teks"].str.len())
    st.dataframe(
        tampil[["doc_id", "kategori", "judul", "url", "jumlah_karakter", "teks"]],
        width="stretch", height=560, hide_index=True,
        column_config={
            "doc_id": st.column_config.NumberColumn("ID", width="small"),
            "kategori": st.column_config.TextColumn("Kategori", width="small"),
            "judul": st.column_config.TextColumn("Judul", width="large"),
            "url": st.column_config.LinkColumn("URL berita", width="medium"),
            "jumlah_karakter": st.column_config.NumberColumn("Karakter", width="small"),
            "teks": st.column_config.TextColumn("Teks (setelah dibersihkan)", width="large"),
        })
    st.download_button("⬇️ Unduh seluruh artikel (CSV)", df_art.to_csv(index=False).encode("utf-8-sig"),
                       "artikel.csv", "text/csv")
    for kat in df_art["kategori"].unique():
        with st.expander(f"📖 Baca teks lengkap — {kat} ({(df_art.kategori == kat).sum()} berita)"):
            for i in df_art.index[df_art.kategori == kat]:
                st.markdown(f"**{i}. {df_art.judul[i]}**")
                if str(df_art.url[i]).startswith("http"):
                    st.markdown(f"[🔗 {df_art.url[i]}]({df_art.url[i]})")
                st.write(df_art.teks[i])
                st.divider()

# ---------------------------------------------------------------- tab 2: kalimat
with tabs[1]:
    st.subheader(f"Seluruh kalimat hasil pemecahan ({len(df_kal)})")
    st.caption("Setiap kalimat menjadi satu node pada graf. Kalimat yang kurang dari "
               f"{MIN_KATA} kata dibuang.")
    st.dataframe(df_kal, width="stretch", height=620, hide_index=True,
                 column_config={"kalimat": st.column_config.TextColumn("Kalimat", width="large"),
                                "judul": st.column_config.TextColumn("Judul", width="medium")})
    st.download_button("⬇️ Unduh kalimat (CSV)", df_kal.to_csv(index=False).encode("utf-8-sig"),
                       "kalimat.csv", "text/csv")

# ---------------------------------------------------------------- tab 3: tf-idf
with tabs[2]:
    st.subheader("Embedding TF-IDF")
    st.caption("Setiap kalimat diubah menjadi vektor TF-IDF. IDF dihitung dari **seluruh kalimat** di korpus.")
    a, b, c = st.columns(3)
    a.metric("Ukuran matriks", f"{X.shape[0]} × {X.shape[1]}")
    b.metric("Sparsity", f"{100 * (1 - X.nnz / (X.shape[0] * X.shape[1])):.1f}% nol")
    c.metric("Rata-rata term/kalimat", f"{X.getnnz(axis=1).mean():.1f}")
    s_idf = pd.Series(idf, index=vocab).sort_values()
    l, r = st.columns(2)
    l.write("**Term paling umum (IDF rendah)**")
    l.dataframe(s_idf.head(15).rename("idf").round(3), width="stretch")
    r.write("**Term paling langka (IDF tinggi)**")
    r.dataframe(s_idf.tail(15).iloc[::-1].rename("idf").round(3), width="stretch")
    st.write("**Term berbobot tertinggi pada seluruh kalimat**")
    tabel_tfidf = pd.DataFrame({
        "doc_id": df_kal["doc_id"], "kategori": df_kal["kategori"],
        "node": "S" + df_kal["kalimat_ke"].astype(str), "kalimat": df_kal["kalimat"],
        "term TF-IDF teratas": [top_terms(X, vocab, i) for i in df_kal.index]})
    st.dataframe(tabel_tfidf, width="stretch", height=560, hide_index=True,
                 column_config={"kalimat": st.column_config.TextColumn("Kalimat", width="large"),
                                "term TF-IDF teratas": st.column_config.TextColumn("Term TF-IDF teratas", width="large")})

# ---------------------------------------------------------------- tab 4: graf semua dokumen
def render_dokumen(r):
    with st.container(border=True):
        st.markdown(f"##### {r['doc_id']}. {r['judul']}")
        if str(r["url"]).startswith("http"):
            st.markdown(f"[🔗 Buka berita asli]({r['url']})")
        if "W" not in r:
            st.info("Dokumen ini kurang dari 2 kalimat, sehingga tidak bisa dibuat graf.")
            return
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Node (kalimat)", r["n"])
        m2.metric("Edge dipertahankan", r["n_edge"])
        m3.metric("Edge dihapus", r["n_dihapus"])
        m4.metric("Density", f"{r['density']:.2f}")
        m5.metric("Iterasi TextRank", r["iters"])

        g, t = st.columns([3, 2])
        with g:
            tampil_html(buat_graf_html(r["W"], r["skor"], r["kalimat"]), 556)
        with t:
            tr = r["tr"].sort_values("peringkat")
            st.markdown(f"**📝 Ringkasan ({TOPK} kalimat teratas)**")
            if r["n_edge"] == 0:
                st.caption("Semua edge terhapus oleh filter, jadi peringkat belum bermakna.")
            top = tr.head(TOPK).sort_values("node", key=lambda s: s.str[1:].astype(int))
            for row in top.itertuples():
                st.markdown(f"- **{row.node}** ({row.textrank:.2f}) — {row.kalimat}")
            st.markdown("**Skor TextRank**")
            st.dataframe(tr[["peringkat", "node", "textrank", "jumlah_tetangga", "kalimat"]],
                         width="stretch", height=260, hide_index=True, key=f"tr_{r['doc_id']}",
                         column_config={"peringkat": st.column_config.NumberColumn("#", width="small"),
                                        "node": st.column_config.TextColumn("Node", width="small"),
                                        "textrank": st.column_config.NumberColumn("TextRank", format="%.3f", width="small"),
                                        "jumlah_tetangga": st.column_config.NumberColumn("Tetangga", width="small"),
                                        "kalimat": st.column_config.TextColumn("Kalimat", width="large")})


with tabs[3]:
    st.subheader(f"Graf kalimat seluruh dokumen ({len(valid)} graf)")
    st.caption("Node = kalimat · edge = cosine similarity ≥ filter · ukuran & warna node = skor TextRank. "
               "Geser slider di sidebar untuk menghapus edge yang lemah; semua graf dan skor ikut diperbarui.")
    with st.expander("📐 Rumus TextRank"):
        st.latex(r"WS(V_i) = (1-d) + d \sum_{V_j \in In(V_i)} \frac{w_{ji}}{\sum_{V_k \in Out(V_j)} w_{jk}} WS(V_j)")
        st.write(f"d = {DAMPING}. Kalimat tanpa edge hanya mendapat skor (1 − d) = {1 - DAMPING:.2f}. "
                 "Panah pada graf hanya penanda visual: ia menunjuk ke kalimat yang skornya lebih tinggi, "
                 "sedangkan perhitungan TextRank memakai bobot dua arah.")

    rekap = pd.DataFrame([{
        "doc_id": r["doc_id"], "kategori": r["kategori"], "judul": r["judul"], "kalimat": r["n"],
        "edge": r["n_edge"], "edge_dihapus": r["n_dihapus"], "density": round(r["density"], 3),
        "kalimat_terpenting": r["tr"].sort_values("peringkat").iloc[0]["kalimat"]} for r in valid])
    st.markdown("**Rekap seluruh dokumen**")
    st.dataframe(rekap, width="stretch", height=300, hide_index=True,
                 column_config={"kalimat_terpenting": st.column_config.TextColumn("Kalimat terpenting", width="large"),
                                "judul": st.column_config.TextColumn("Judul", width="medium")})
    all_tr = pd.concat([r["tr"] for r in valid], ignore_index=True)
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Unduh skor TextRank semua kalimat (CSV)", all_tr.to_csv(index=False).encode("utf-8-sig"),
                       "textrank_semua.csv", "text/csv")
    d2.download_button("⬇️ Unduh rekap dokumen (CSV)", rekap.to_csv(index=False).encode("utf-8-sig"),
                       "rekap_dokumen.csv", "text/csv")

    kategori = list(df_art["kategori"].unique())
    sub_tabs = st.tabs([f"{k.title()} ({(df_art.kategori == k).sum()})" for k in kategori])
    for kat, stab in zip(kategori, sub_tabs):
        with stab:
            for r in hasil:
                if r["kategori"] == kat:
                    render_dokumen(r)
