import html as _html
import json

import networkx as nx
from pyvis.network import Network
from IPython.display import HTML, display

# Palet komunitas (mirip tampilan Gephi: hijau, magenta, merah, dst.)
COMM_COLORS = ["#e8625f", "#4fb85a", "#c767e0", "#2fa8cc", "#f2a33a", "#7d6be0",
               "#d6b422", "#e86aa6", "#7fbf3f", "#3f8de0", "#a0522d", "#8a8f98"]


def detect_communities(G, seed=42):
    """Deteksi komunitas (Louvain) pada versi tak-berarah dari graph."""
    comms = nx.community.louvain_communities(G.to_undirected(), seed=seed)
    comms = sorted(comms, key=len, reverse=True)
    return {n: i for i, c in enumerate(comms) for n in c}, comms


def _rgba(hex_color, alpha):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


_EXTRA_JS = """
<script>
(function () {
  var follow = true;
  function freezeLayout() { network.setOptions({physics: {enabled: false}}); }
  // layout dihitung sekali (stabilisasi) lalu dibekukan -> tidak ada gerakan otomatis
  if (network.physics && network.physics.stabilized) { freezeLayout(); }
  else { network.once("stabilizationIterationsDone", freezeLayout); network.once("stabilized", freezeLayout); }
  // fisika hanya aktif saat node digeser, supaya tetangga ikut bergerak
  network.on("dragStart", function (p) { if (follow && p.nodes.length) network.setOptions({physics: {enabled: true}}); });
  network.on("dragEnd", function () { freezeLayout(); });
  function reset() {
    nodes.update(nodes.get().map(function (n) { return {id: n.id, opacity: 1, font: {color: "#222222", strokeWidth: 3}}; }));
    edges.update(edges.get().map(function (e) { return {id: e.id, hidden: false}; }));
  }
  function highlight(id) {
    var keep = new Set(network.getConnectedNodes(id)); keep.add(id);
    var conn = new Set(network.getConnectedEdges(id));
    nodes.update(nodes.get().map(function (n) { var k = keep.has(n.id); return {id: n.id, opacity: k ? 1 : 0.07, font: k ? {color: "#222222", strokeWidth: 3} : {color: "rgba(0,0,0,0)", strokeWidth: 0}}; }));
    edges.update(edges.get().map(function (e) { return {id: e.id, hidden: !conn.has(e.id)}; }));
  }
  network.on("click", function (p) {
    if (p.nodes.length) highlight(p.nodes[0]); else reset();
  });
  document.getElementById("pr-follow").onchange = function () { follow = this.checked; };
  document.getElementById("pr-fit").onclick = function () { reset(); network.fit({animation: true}); };
  document.getElementById("pr-search").addEventListener("keydown", function (e) {
    if (e.key !== "Enter") return;
    var q = this.value.trim().toLowerCase();
    var hit = nodes.get().find(function (n) { return String(n.id).toLowerCase().indexOf(q) >= 0; });
    if (hit) {
      network.selectNodes([hit.id]);
      network.focus(hit.id, {scale: 1.3, animation: {duration: 600}});
      highlight(hit.id);
    }
  });
})();
</script>
"""


def build_interactive_graph(G, pr, top_n=300, label_top=None, height=780,
                            bg="#f7f7f9", edge_opacity=0.35, arrows=False, seed=42):
    """Graph dinamis bergaya Gephi: warna per komunitas, node = PageRank, drag/zoom/hover/klik.

    label_top=None -> semua node berlabel (label kecil otomatis tersembunyi saat zoom-out,
    muncul saat zoom-in). label_top=20 -> hanya 20 node teratas yang berlabel.
    Mengembalikan string HTML (bisa disimpan, atau dipakai st.components.v1.html).
    """
    top = sorted(pr, key=pr.get, reverse=True)[:top_n]
    H = G.subgraph(top).copy()
    H.remove_nodes_from(list(nx.isolates(H)))
    comm_of, comms = detect_communities(H, seed)
    col = lambda n: COMM_COLORS[comm_of[n] % len(COMM_COLORS)]
    labeled = None if label_top is None else set(sorted(H.nodes(), key=lambda n: -pr[n])[:label_top])

    vals = [pr[n] for n in H.nodes()]
    lo, hi = min(vals), max(vals)
    norm = {n: (pr[n] - lo) / ((hi - lo) or 1) for n in H.nodes()}

    net = Network(height=f"{height}px", width="100%", directed=True, bgcolor=bg,
                  font_color="#222222", cdn_resources="in_line")

    for n in H.nodes():
        c = col(n)
        short = n if len(n) <= 32 else n[:30] + "…"
        net.add_node(
            n, label=short if (labeled is None or n in labeled) else " ",
            value=float(pr[n]),
            color={"background": c, "border": "#ffffff",
                   "highlight": {"background": c, "border": "#222222"},
                   "hover": {"background": c, "border": "#222222"}},
            title=(f"{n}\nPageRank: {pr[n]:.5f}\nTautan masuk: {H.in_degree(n)}"
                   f"\nTautan keluar: {H.out_degree(n)}\nKomunitas: {comm_of[n] + 1}"))

    for u, v in H.edges():
        net.add_edge(u, v, color=_rgba(col(u), edge_opacity), width=0.5 + 1.8 * norm[u])

    options = {
        "nodes": {"shape": "dot", "borderWidth": 0.8, "borderWidthSelected": 2,
                  "font": {"size": 12, "face": "Inter, Segoe UI, Arial", "strokeWidth": 3,
                           "strokeColor": bg},
                  "scaling": {"min": 5, "max": 46,
                              "label": {"enabled": True, "min": 9, "max": 34,
                                        "drawThreshold": 8, "maxVisible": 40}}},
        "edges": {"smooth": {"type": "continuous"}, "selectionWidth": 2,
                  "arrows": {"to": {"enabled": arrows, "scaleFactor": 0.35}}},
        "physics": {"solver": "forceAtlas2Based",
                    "forceAtlas2Based": {"gravitationalConstant": -45, "centralGravity": 0.008,
                                         "springLength": 95, "springConstant": 0.06,
                                         "damping": 0.5, "avoidOverlap": 0.6},
                    "maxVelocity": 45, "minVelocity": 0.75,
                    "stabilization": {"enabled": True, "iterations": 400, "updateInterval": 25}},
        "interaction": {"hover": True, "tooltipDelay": 80, "hideEdgesOnDrag": True,
                        "navigationButtons": False, "keyboard": True, "multiselect": False},
    }
    net.set_options(json.dumps(options))
    page = net.generate_html()

    # --- overlay: legenda komunitas + kontrol ---
    rows = ""
    for i, c in enumerate(comms[:10]):
        names = sorted(c, key=lambda n: -pr[n])[:3]
        rows += (f'<div class="r"><span class="d" style="background:{COMM_COLORS[i % len(COMM_COLORS)]}"></span>'
                 f'<b>Komunitas {i + 1}</b> ({len(c)})<br><small>{_html.escape(", ".join(names))}</small></div>')
    overlay = f"""
<style>
  #pr-ui {{position:fixed;top:10px;left:10px;z-index:9;font:12px Inter,Segoe UI,Arial,sans-serif;
          background:rgba(255,255,255,.92);border:1px solid #ddd;border-radius:10px;padding:10px 12px;
          max-width:250px;color:#222;box-shadow:0 2px 8px rgba(0,0,0,.08)}}
  #pr-ui .t{{font-weight:700;font-size:13px;margin-bottom:6px}}
  #pr-ui .r{{margin:5px 0;line-height:1.25}} #pr-ui small{{color:#666}}
  #pr-ui .d{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}}
  #pr-ctl{{position:fixed;top:10px;right:10px;z-index:9;display:flex;gap:6px;font:12px Inter,Arial,sans-serif}}
  #pr-ctl input,#pr-ctl button{{padding:6px 10px;border:1px solid #ccc;border-radius:8px;background:#fff;font:inherit}}
  #pr-ctl button{{cursor:pointer}} #pr-ctl button:hover{{background:#f0f0f5}}
  #pr-hint{{position:fixed;bottom:8px;left:12px;z-index:9;font:11px Arial,sans-serif;color:#777}}
</style>
<div id="pr-ui"><div class="t">{len(H)} node &middot; {H.number_of_edges()} tautan &middot; {len(comms)} komunitas</div>{rows}</div>
<div id="pr-ctl"><input id="pr-search" placeholder="Cari node + Enter"><button id="pr-fit">Reset tampilan</button>
<label style="display:flex;align-items:center;gap:4px;background:#fff;border:1px solid #ccc;border-radius:8px;padding:6px 10px"><input type="checkbox" id="pr-follow" checked> Tetangga ikut bergerak</label></div>
<div id="pr-hint">Seret node &middot; scroll untuk zoom &middot; tetangga ikut bergerak saat digeser · klik node untuk menyorot &middot; klik area kosong untuk reset</div>
"""
    page = page.replace("</body>", overlay + _EXTRA_JS + "</body>")
    return page


def show_in_notebook(page_html, height=800):
    """Tampilkan HTML interaktif di dalam sel notebook (iframe srcdoc)."""
    display(HTML(f'<iframe srcdoc="{_html.escape(page_html, quote=True)}" width="100%" '
                 f'height="{height}" style="border:1px solid #ddd;border-radius:8px"></iframe>'))
