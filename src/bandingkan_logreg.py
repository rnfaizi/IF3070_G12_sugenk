import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.models import LogisticRegression


def bandingkan_logreg(X_train, y_train, X_val, y_val, reg_lambda=0.01, l1_ratio=0.5, n_epochs=3000, learning_rate=0.1):
    n = len(y_train)
    rasio = {"l2": 0.0, "l1": 1.0, "elasticnet": l1_ratio}
    baris = []
    for penalty, r in rasio.items():
        model = {
            "scratch": LogisticRegression(penalty=penalty, reg_lambda=reg_lambda, l1_ratio=l1_ratio, n_epochs=n_epochs, learning_rate=learning_rate, tol=1e-8),
            "sklearn": SkLogisticRegression(C=1 / (reg_lambda * n), l1_ratio=r, solver="saga", max_iter=5000, tol=1e-6),
        }
        for sumber, m in model.items():
            t = time.time()
            m.fit(X_train, y_train)
            durasi = time.time() - t
            proba = m.predict_proba(X_val)[:, 1]
            pred = (proba >= 0.5).astype(int)
            coef = m.weights_ if sumber == "scratch" else m.coef_.ravel()
            baris.append({
                "penalty": penalty,
                "sumber": sumber,
                "roc_auc": roc_auc_score(y_val, proba),
                "accuracy": accuracy_score(y_val, pred),
                "f1": f1_score(y_val, pred),
                "bobot_nol": int(np.sum(np.abs(coef) < 1e-4)),
                "waktu_s": durasi,
            })
    return pd.DataFrame(baris).round(4)