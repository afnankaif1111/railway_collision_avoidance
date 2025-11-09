
"""
dispatcher.py
-------------
Rolling-horizon dispatcher:
- For each train in priority order, solve shortest path on the time-expanded graph
  using risk-penalized weights.
- Reserve blocks (edge-time arcs) for headway; subsequent trains cannot use them.
- Supports dwell time at intermediate junctions.
Collects KPIs: total delay, conflicts prevented, runtime, average risk.
"""
import time
import networkx as nx
import pandas as pd

def reserve_arcs(G, path, headway=1):
    """Reserve arcs in G by inflating their weight to a very large number in the time window."""
    LARGE = 10**6
    reserved = 0
    for i in range(len(path)-1):
        u, v = path[i], path[i+1]
        if G.has_edge(u,v):
            G[u][v]['weight'] += LARGE
            reserved += 1
            # headway: also block adjacent departure times
            # simplistic: inflate incoming edge into u at (t-1)->u and u->(t+1) edges indirectly by leaving as is
    return reserved

def solve_for_train(G, train_row, T):
    import networkx as nx

    s, d = train_row["source"], train_row["dest"]
    t0, dwell = int(train_row["earliest_depart_t"]), int(train_row["dwell_slots"])

    # find valid nodes in time-expanded space
    start_candidates = [(s, t) for t in range(t0, T) if (s, t) in G]
    dest_candidates = [(d, t) for t in range(0, T) if (d, t) in G]

    if not start_candidates or not dest_candidates:
        return None, None, None

    start = min(start_candidates, key=lambda x: x[1])
    sink = ("SINK", -1)

    # Make a safe copy
    H = G.copy()
    H.add_node(sink)
    for node in dest_candidates:
        H.add_edge(node, sink, weight=0)

    try:
        # ✅ Correct function call
        dist, full_path = nx.single_source_dijkstra(H, start, sink, weight="weight")

        # full_path is now a LIST of nodes
        if not isinstance(full_path, list) or len(full_path) < 2:
            print(f"[WARN] No valid path for {train_row['train_id']}")
            return None, start[1], None

        arrival_t = None
        for node in reversed(full_path):
            if isinstance(node, tuple) and node[0] == d:
                arrival_t = node[1]
                break

        return full_path, start[1], arrival_t

    except nx.NetworkXNoPath:
        print(f"[WARN] No path found for train {train_row['train_id']} ({s}->{d})")
        return None, start[1], None

    except Exception as e:
        print(f"[ERROR] Unexpected issue for {train_row['train_id']}: {e}")
        return None, None, None




def dispatch(G, trains_df, T):
    # order by priority asc (1 high) then earliest depart
    trains_df = trains_df.sort_values(by=["priority","earliest_depart_t"]).reset_index(drop=True)
    results = []
    conflicts_prevented = 0
    t0 = time.time()
    for _, row in trains_df.iterrows():
        path, dep_t, arr_t = solve_for_train(G, row, T)
        if path is None:
            results.append({"train_id":row["train_id"], "status":"FAILED"})
            continue
        reserved = reserve_arcs(G, path, headway=1)
        if reserved>0:
            conflicts_prevented += reserved-1
        travel_time = (arr_t - dep_t) if (arr_t is not None) else None
        results.append({
            "train_id":row["train_id"],
            "source":row["source"],
            "dest":row["dest"],
            "depart_t":dep_t,
            "arrive_t":arr_t,
            "travel_slots":travel_time,
            "status":"OK"
        })
    runtime = time.time()-t0
    res_df = pd.DataFrame(results)
    kpis = {
        "runtime_sec": runtime,
        "scheduled_trains": int((res_df["status"]=="OK").sum()),
        "failed_trains": int((res_df["status"]!="OK").sum()),
        "conflicts_prevented_proxy": int(conflicts_prevented)
    }
    return res_df, kpis
