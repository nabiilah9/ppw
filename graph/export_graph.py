import datetime
import json
import os

import networkx as nx


def detect_communities(G, seed=42):
    """Komunitas Louvain; indeks 0 = komunitas terbesar."""
    comms = sorted(nx.community.louvain_communities(G.to_undirected(), seed=seed), key=len, reverse=True)
    return {n: i for i, c in enumerate(comms) for n in c}, comms


def export_graph_json(G, pr, node_depth=None, path="web-viewer/graph.json", top_n=None, meta=None):
    """Simpan graph + PageRank + komunitas ke JSON untuk dibaca web viewer.

    Format:
      {"meta": {...},
       "nodes": [{"id","pagerank","in_degree","out_degree","community","depth"}, ...],
       "edges": [{"source","target"}, ...]}
    """
    order = sorted(G.nodes(), key=lambda n: -pr[n])
    H = G.subgraph(order[:top_n] if top_n else order).copy()
    H.remove_nodes_from(list(nx.isolates(H)))
    comm_of, comms = detect_communities(H)
    node_depth = node_depth or {}

    nodes = [{
        "id": n,
        "pagerank": round(float(pr[n]), 8),
        "in_degree": H.in_degree(n),
        "out_degree": H.out_degree(n),
        "community": comm_of[n],
        "depth": node_depth.get(n),
    } for n in sorted(H.nodes(), key=lambda n: -pr[n])]
    edges = [{"source": u, "target": v} for u, v in H.edges()]

    payload = {
        "meta": {**(meta or {}),
                 "n_nodes": len(nodes), "n_edges": len(edges), "n_communities": len(comms),
                 "generated_at": datetime.datetime.now().isoformat(timespec="seconds")},
        "nodes": nodes,
        "edges": edges,
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Tersimpan: {path} ({len(nodes)} node, {len(edges)} edge, {len(comms)} komunitas, "
          f"{os.path.getsize(path) / 1024:.0f} KB)")
    return path
