
"""
animate_dispatch_final.py
-------------------------
Runs the hybrid railway dispatch simulation and exports both GIF and MP4 animations.
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter
import networkx as nx

# Import local modules (assumes same folder as this script)
sys.path.append(".")
from data_gen import write_all
from risk_model import train_and_save
from time_expanded_graph import build_teg
from dispatcher import reserve_arcs

def solve_for_train_full(G, train_row, T):
    import networkx as nx
    s, d = train_row["source"], train_row["dest"]
    t0 = int(train_row["earliest_depart_t"])
    starts = [(s,t) for t in range(t0, T) if (s,t) in G]
    if not starts: return None
    start = min(starts, key=lambda x: x[1])
    targets = [(d,t) for t in range(0, T) if (d,t) in G]
    if not targets: return None

    H = G.copy()
    sink = ("SINK", -1)
    H.add_node(sink)
    for node in targets:
        H.add_edge(node, sink, weight=0)
    try:
        dist, full_path = nx.single_source_dijkstra(H, start, sink, weight="weight")
        return full_path
    except nx.NetworkXNoPath:
        return None

def path_to_timeseries(full_path, T):
    ts = {}
    prev_node, prev_t = None, None
    for node in full_path:
        if isinstance(node, tuple) and len(node)==2 and node[0] != "SINK":
            node_id, t = node
            if prev_t is not None:
                for tt in range(prev_t+1, t):
                    ts[tt] = prev_node
            ts[t] = node_id
            prev_node, prev_t = node_id, t
    if prev_t is not None:
        for tt in range(prev_t+1, T):
            ts[tt] = prev_node
    return ts

def main():
    os.makedirs("anim_outputs", exist_ok=True)
    stats = write_all(out_dir="data", rows=5, cols=10, horizon_hours=4, slot_minutes=2, n_trains=20)
    metrics = train_and_save(env_csv="data/environment.csv", edges_csv="data/edges.csv", out_path="models/risk_model.joblib")
    G, T = build_teg(nodes_csv="data/nodes.csv", edges_csv="data/edges.csv",
                     time_csv="data/time_slots.csv", risk_model="models/risk_model.joblib",
                     env_csv="data/environment.csv", risk_penalty=6.0)
    trains = pd.read_csv("data/train_requests.csv").sort_values(by=["priority","earliest_depart_t"]).reset_index(drop=True)

    nodes = pd.read_csv("data/nodes.csv")
    pos = {row["node_id"]:(row["col"], -row["row"]) for _, row in nodes.iterrows()}
    edges_df = pd.read_csv("data/edges.csv")
    baseG = nx.Graph()
    baseG.add_nodes_from(list(pos.keys()))
    for _, e in edges_df.iterrows():
        baseG.add_edge(e["u"], e["v"])

    N_ANIM = min(12, len(trains))
    trajectories = {}
    selected = trains.head(N_ANIM).copy()
    for _, tr in selected.iterrows():
        fp = solve_for_train_full(G, tr, T)
        if fp is None: 
            continue
        reserve_arcs(G, fp, headway=1)
        trajectories[tr["train_id"]] = path_to_timeseries(fp, T)

    fig, ax = plt.subplots(figsize=(8,6))
    ax.set_title("Railway Collision Avoidance — Animated Dispatch (Hybrid AI + Algorithms)")
    ax.set_xlabel("X (grid columns)")
    ax.set_ylabel("Y (grid rows)")
    nx.draw_networkx_edges(baseG, pos=pos, ax=ax, alpha=0.3)
    nx.draw_networkx_nodes(baseG, pos=pos, ax=ax, node_size=30)
    time_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=10, color="darkred")

    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    pad = 1
    ax.set_xlim(min(xs)-pad, max(xs)+pad)
    ax.set_ylim(min(ys)-pad, max(ys)+pad)
    ax.set_aspect('equal', adjustable='box')

    colors = plt.cm.tab10(np.linspace(0,1,N_ANIM))
    scatters = {}
    for i, tid in enumerate(trajectories.keys()):
        scatters[tid] = ax.scatter([], [], s=60, color=colors[i], label=tid)

    ax.legend(loc="upper right", fontsize=8)

    def update(frame_t):
        time_text.set_text(f"Time slot: {frame_t}/{T-1}")
        for tid, scat in scatters.items():
            node = trajectories.get(tid, {}).get(frame_t, None)
            if node is None or node not in pos:
                scat.set_offsets(np.array([[],[]]).T)
            else:
                x, y = pos[node]
                scat.set_offsets(np.array([[x, y]]))
        return [time_text] + list(scatters.values())

    anim = FuncAnimation(fig, update, frames=range(T), interval=200, blit=True)

    # --- Save both versions ---
    out_gif = "anim_outputs/railway_animation.gif"
    anim.save(out_gif, writer=PillowWriter(fps=5))
    print(f"✅ Saved GIF animation to {out_gif}")

    out_mp4 = "anim_outputs/railway_animation.mp4"
    writer = FFMpegWriter(fps=6, bitrate=2000)
    anim.save(out_mp4, writer=writer, dpi=150)
    print(f"🎬 Saved HD MP4 animation to {out_mp4}")

if __name__ == "__main__":
    main()
