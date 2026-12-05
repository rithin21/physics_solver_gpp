import hashlib
import numpy as np
from collections import Counter

def wl_histogram(nodes, edges, iterations=3):
    """nodes: {node_id: label}; edges: [(src, dst, edge_label)]"""
    out = {n: [] for n in nodes}
    inc = {n: [] for n in nodes}
    for s, d, l in edges:
        out[s].append((l, d))
        inc[d].append((l, s))

    labels = dict(nodes)
    hist = Counter(f"0:{lab}" for lab in labels.values())

    for it in range(1, iterations + 1):
        new = {}
        for n in nodes:
            o = sorted(f"{l}>{labels[m]}" for l, m in out[n])
            i = sorted(f"{l}<{labels[m]}" for l, m in inc[n])
            sig = f"{labels[n]}|{','.join(o)}|{','.join(i)}"
            new[n] = hashlib.blake2b(sig.encode(), digest_size=8).hexdigest()
        labels = new
        hist.update(f"{it}:{lab}" for lab in labels.values())
    return hist

def wl_kernel(h1, h2):
    """Normalised WL kernel (cosine over histograms)."""
    dot = sum(v * h2.get(k, 0) for k, v in h1.items())
    n1 = sum(v * v for v in h1.values()) ** 0.5
    n2 = sum(v * v for v in h2.values()) ** 0.5
    return dot / (n1 * n2) if n1 and n2 else 0.0

def wl_vector(hist, dim=512):
    """Feature-hash to a fixed-size vector so it can go into FAISS."""
    v = np.zeros(dim, dtype="float32")
    for k, c in hist.items():
        h = int(hashlib.blake2b(k.encode(), digest_size=8).hexdigest(), 16)
        v[h % dim] += c if (h >> 63) & 1 else -c   # signed hashing
    n = np.linalg.norm(v)
    return v / n if n else v