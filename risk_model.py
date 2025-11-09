
"""
risk_model.py
-------------
Trains a supervised model to predict **edge-time collision/incident risk**
from synthesized features:
- headway utilization, block occupancy, environment(weather, faults, congestion),
- recent delays and priority interactions.
Uses GradientBoostingClassifier (no external deps).
Outputs a sklearn joblib model.
"""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
import joblib

def make_training_table(env, edges, T):
    # synthesize a table of (edge, t) with features and a noisy label
    rows = []
    for _, e in edges.iterrows():
        for t in range(T):
            headway_util = np.clip(np.random.normal(0.4,0.25),0,1)
            # combine environment with edge characteristics
            weather = env.loc[t, "weather"]
            signal = env.loc[t, "signal_fault"]
            congestion = env.loc[t, "congestion"]
            blocks = e["num_blocks"]
            km = e["km"]
            # label: higher risk if bad weather, signal fault, high congestion, long blocks
            logit = -2.0 + 2.5*weather + 1.8*signal + 2.2*congestion + 0.15*blocks + 0.05*km + 0.8*headway_util
            p = 1/(1+np.exp(-logit))
            y = np.random.binomial(1, p)
            rows.append([e["edge_id"], t, headway_util, weather, signal, congestion, blocks, km, y])
    df = pd.DataFrame(rows, columns=["edge_id","t","headway_util","weather","signal_fault","congestion","blocks","km","risk"])
    return df

def train_and_save(env_csv="data/environment.csv", edges_csv="data/edges.csv", out_path="models/risk_model.joblib"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    env = pd.read_csv(env_csv).set_index("t")
    edges = pd.read_csv(edges_csv)
    T = env.shape[0]
    d = make_training_table(env, edges, T)
    X = d[["headway_util","weather","signal_fault","congestion","blocks","km"]].values
    y = d["risk"].values
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=7,stratify=y)
    clf = GradientBoostingClassifier(random_state=7)
    clf.fit(X_train,y_train)
    pred = clf.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, pred)
    yhat = (pred>0.5).astype(int)
    acc = accuracy_score(y_test,yhat)
    f1 = f1_score(y_test,yhat)
    joblib.dump({"model":clf, "metrics":{"AUC":auc,"ACC":acc,"F1":f1}}, out_path)
    return {"AUC":auc,"ACC":acc,"F1":f1, "rows":len(d)}

if __name__=="__main__":
    m = train_and_save()
    print("Trained risk model:", m)
