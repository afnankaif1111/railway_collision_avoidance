
"""
time_expanded_graph.py
----------------------
Builds a **time-expanded graph (TEG)** with nodes (physical_node, t)
and edges representing: waiting, traversing, and dwell. Edge weights are
nominal travel time + dynamic risk penalty from learned model.
"""
import numpy as np
import pandas as pd
import networkx as nx
import joblib

def build_teg(nodes_csv="data/nodes.csv", edges_csv="data/edges.csv",
              time_csv="data/time_slots.csv", risk_model="models/risk_model.joblib",
              env_csv="data/environment.csv", risk_penalty=10.0):
    nodes = pd.read_csv(nodes_csv)
    edges = pd.read_csv(edges_csv)
    time = pd.read_csv(time_csv)
    env = pd.read_csv(env_csv).set_index("t")
    T = time["t"].max()+1

    G = nx.DiGraph()
    # add time-layered nodes
    for _,n in nodes.iterrows():
        for t in range(T):
            G.add_node((n["node_id"], t))

    # load risk model
    bundle = joblib.load(risk_model)
    clf = bundle["model"]

    # add waiting edges
    for _,n in nodes.iterrows():
        for t in range(T-1):
            G.add_edge((n["node_id"], t), (n["node_id"], t+1), weight=1.0)  # 1 slot wait

    # traversal edges (u,t) -> (v, t+tau)
    for _,e in edges.iterrows():
        u, v = e["u"], e["v"]
        tau = max(1, int(np.ceil(e["nominal_hours"]*60/2)))  # since slot=2 minutes
        for t in range(0, T - tau):
            # risk features
            headway_util = np.clip(np.random.normal(0.5,0.2),0,1)
            weather = env.loc[t, "weather"]
            signal = env.loc[t, "signal_fault"]
            congestion = env.loc[t, "congestion"]
            X = [[headway_util, weather, signal, congestion, e["num_blocks"], e["km"]]]
            p_risk = clf.predict_proba(X)[0,1]
            penalty = risk_penalty * p_risk
            G.add_edge((u,t), (v, t+tau), weight=tau + penalty, meta={"risk":p_risk,"tau":tau,"edge_id":e["edge_id"]})
    return G, T
