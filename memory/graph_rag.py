import networkx as nx, pickle
from pathlib import Path
from datetime import datetime
from utils.entity_extractor import extract_entities
from config import GRAPH_PATH, GRAPH_HTML

class GraphMemory:
    def __init__(self):
        self.path = GRAPH_PATH
        self.G = self._load()

    def _load(self):
        if Path(self.path).exists():
            with open(self.path,"rb") as f: return pickle.load(f)
        return nx.DiGraph()

    def _save(self):
        with open(self.path,"wb") as f: pickle.dump(self.G, f)

    def ingest(self, text, ts=None):
        ts = ts or datetime.now().isoformat()
        ents = extract_entities(text)
        for e in ents:
            if not self.G.has_node(e): self.G.add_node(e, mentions=0, first_seen=ts)
            self.G.nodes[e]["mentions"] = self.G.nodes[e].get("mentions",0) + 1
            self.G.nodes[e]["last_seen"] = ts
        for i,a in enumerate(ents):
            for b in ents[i+1:]:
                if a==b: continue
                if self.G.has_edge(a,b): self.G[a][b]["weight"] += 1
                else: self.G.add_edge(a,b, weight=1, context=text[:100], time=ts)
        self._save()

    def query(self, query, hops=2):
        ents = extract_entities(query)
        out  = []
        for e in ents:
            if e not in self.G: continue
            nb = nx.single_source_shortest_path(self.G, e, cutoff=hops)
            for n in list(nb.keys())[:5]:
                if n!=e and self.G.has_edge(e,n):
                    ctx = self.G[e][n].get("context","")
                    w   = self.G[e][n].get("weight",1)
                    out.append(f"{e} → {n} ({w}x): {ctx[:80]}")
        return out[:4]

    def get_stats(self):
        return {"nodes":self.G.number_of_nodes(),"edges":self.G.number_of_edges(),
                "top_entities":sorted(
                    [(n,d.get("mentions",0)) for n,d in self.G.nodes(data=True)],
                    key=lambda x:x[1],reverse=True)[:5]}

    def get_nodes(self): return list(self.G.nodes())

    def render_html(self, highlight=None):
        try:
            from pyvis.network import Network
        except: return ""
        if self.G.number_of_nodes()==0: return ""
        net = Network(height="420px", width="100%",
                      bgcolor="#0f0f1a", font_color="#ccc")
        options = """{
            "nodes": {"font": {"size": 12}},
            "edges": {"smooth": {"type": "dynamic"}},
            "physics": {"stabilization": {"iterations": 80}},
            "interaction": {
                "navigationButtons": true,
                "zoomSpeed": 0.3
            }
        }"""
        net.set_options(options)
        for n,d in self.G.nodes(data=True):
            sz    = min(10 + d.get("mentions",1)*4, 40)
            color = "#7F77DD" if n==highlight else "#1D9E75"
            net.add_node(n, label=n, color=color, size=sz,
                         title=f"Mentions: {d.get('mentions',1)}")
        for u,v,d in self.G.edges(data=True):
            net.add_edge(u,v, width=min(d.get("weight",1),5),
                         title=d.get("context","")[:80])
        net.save_graph(GRAPH_HTML)
        return GRAPH_HTML
