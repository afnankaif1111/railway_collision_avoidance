
"""
simulate.py
-----------
End-to-end runner:
1) Generate data
2) Train risk model
3) Build time-expanded graph with risk penalties
4) Dispatch trains with rolling horizon
5) Save KPIs
"""
import os, json
import pandas as pd
from data_gen import write_all
from risk_model import train_and_save
from time_expanded_graph import build_teg
from dispatcher import dispatch

def run_all(out_dir="outputs"):
    os.makedirs(out_dir, exist_ok=True)
    stats = write_all(out_dir="data", rows=5, cols=10, n_trains=35)
    metrics = train_and_save()
    G, T = build_teg(risk_penalty=8.0)
    trains = pd.read_csv("data/train_requests.csv")
    res_df, kpis = dispatch(G, trains, T)
    res_csv = os.path.join(out_dir, "dispatch_results.csv")
    res_df.to_csv(res_csv, index=False)
    with open(os.path.join(out_dir,"kpis.json"),"w") as f:
        json.dump({"data_stats":stats, "risk_model_metrics":metrics, "dispatcher_kpis":kpis}, f, indent=2)
    return {"results_csv":res_csv, "kpis_json": os.path.join(out_dir,"kpis.json")}

if __name__=="__main__":
    paths = run_all()
    print("Artifacts:", paths)
