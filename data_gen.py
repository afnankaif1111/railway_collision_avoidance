
"""
data_gen.py
-----------
Generates a reproducible **time-expanded** synthetic railway dataset:
- Directed rail network with blocks and headway
- Time discretization into slots
- Stochastic delays, weather, and signal faults
- Train requests (OD, earliest departure, priority, dwell)
Outputs parquet/csv files under ./data.
"""

import os
import numpy as np
import pandas as pd
rng = np.random.default_rng(42)

def make_grid_network(rows=5, cols=10, base_speed_kmph=90.0, p_diag=0.15):
    """
    Construct a rectangular grid as a proxy railway graph.
    Each cell is a station node (r,c). Edges exist horizontally and vertically,
    optionally diagonals to simulate junction shortcuts.
    Returns nodes(DataFrame) and edges(DataFrame) with block length and nominal travel time.
    """
    nodes = []
    for r in range(rows):
        for c in range(cols):
            nodes.append((f"S_{r}_{c}", r, c, bool(rng.random() < 0.2)))  # is_junction ~ Bernoulli(0.2)
    nodes_df = pd.DataFrame(nodes, columns=["node_id","row","col","is_junction"])

    edges = []
    def add_edge(u,v,km):
        # symmetric directed edges
        for (a,b) in [(u,v),(v,u)]:
            eid = f"E_{a}_{b}"
            edges.append([eid, a, b, km, km/(base_speed_kmph), int(np.ceil(km/1.0))])  # blocks ~ km
    for r in range(rows):
        for c in range(cols):
            u = f"S_{r}_{c}"
            if c+1<cols:
                v = f"S_{r}_{c+1}"
                add_edge(u,v, km = rng.uniform(2.0, 5.0))
            if r+1<rows:
                v = f"S_{r+1}_{c}"
                add_edge(u,v, km = rng.uniform(2.0, 6.0))
            if c+1<cols and r+1<rows and rng.random()<p_diag:
                v = f"S_{r+1}_{c+1}"
                add_edge(u,v, km = rng.uniform(3.0, 7.0))
    edges_df = pd.DataFrame(edges, columns=["edge_id","u","v","km","nominal_hours","num_blocks"])
    return nodes_df, edges_df

def make_time_slots(horizon_hours=3.0, slot_minutes=2):
    T = int(horizon_hours*60/slot_minutes)
    slots = pd.DataFrame({"t": np.arange(T), "minute": np.arange(T)*slot_minutes})
    return slots, T

def sample_train_requests(nodes_df, n_trains=30, T=90):
    nodes = nodes_df["node_id"].tolist()
    reqs = []
    for i in range(n_trains):
        s, d = rng.choice(nodes,2, replace=False)
        depart = int(rng.integers(low=0, high=max(1, T//3)))
        prio = int(rng.integers(1,4)) # 1-high, 3-low
        dwell = int(rng.integers(1,4)) # slots at stations
        reqs.append([f"TR{i:03d}", s, d, depart, prio, dwell])
    return pd.DataFrame(reqs, columns=["train_id","source","dest","earliest_depart_t","priority","dwell_slots"])

def sample_environment(T):
    """Stochastic exogenous factors that evolve over time."""
    weather = np.clip(rng.normal(loc=0.2, scale=0.15, size=T), 0, 1)             # 0 clear -> 1 severe
    signal_fault = rng.binomial(1, p=0.03, size=T)                               # rare faults
    congestion = np.clip(rng.normal(loc=0.3, scale=0.2, size=T), 0, 1)
    env = pd.DataFrame({"t": np.arange(T), "weather":weather, "signal_fault":signal_fault, "congestion":congestion})
    return env

def write_all(out_dir="data", rows=5, cols=10, horizon_hours=3, slot_minutes=2, n_trains=30):
    os.makedirs(out_dir, exist_ok=True)
    nodes_df, edges_df = make_grid_network(rows, cols)
    slots_df, T = make_time_slots(horizon_hours, slot_minutes)
    trains_df = sample_train_requests(nodes_df, n_trains, T)
    env_df = sample_environment(T)

    nodes_df.to_csv(os.path.join(out_dir, "nodes.csv"), index=False)
    edges_df.to_csv(os.path.join(out_dir, "edges.csv"), index=False)
    slots_df.to_csv(os.path.join(out_dir, "time_slots.csv"), index=False)
    trains_df.to_csv(os.path.join(out_dir, "train_requests.csv"), index=False)
    env_df.to_csv(os.path.join(out_dir, "environment.csv"), index=False)
    return {"nodes":len(nodes_df), "edges":len(edges_df), "T":T, "trains":len(trains_df)}

if __name__ == "__main__":
    stats = write_all()
    print("Generated:", stats)
