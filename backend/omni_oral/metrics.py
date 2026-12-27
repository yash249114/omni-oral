"""Binary classification metrics used in the paper (eq. 5-9), macro-averaged."""
import numpy as np


def binary_report(y_true, prob, thr: float = 0.5) -> dict:
    y = np.asarray(y_true).astype(int)
    p = (np.asarray(prob) >= thr).astype(int)
    tp = int(((p == 1) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())

    def prf(tp_, fp_, fn_):
        pr = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        rc = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        return pr, rc, f1

    p1, r1, f11 = prf(tp, fp, fn)     # OPMD as positive
    p0, r0, f10 = prf(tn, fn, fp)     # Benign as positive
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    out = dict(
        accuracy=(tp + tn) / max(len(y), 1),
        precision=(p0 + p1) / 2, recall=(r0 + r1) / 2, f1=(f10 + f11) / 2, mcc=float(mcc),
        confusion=[[tn, fp], [fn, tp]],
        per_class={"Benign": dict(precision=p0, recall=r0, f1=f10, support=int((y == 0).sum())),
                   "OPMD": dict(precision=p1, recall=r1, f1=f11, support=int((y == 1).sum()))},
    )
    try:
        from sklearn.metrics import roc_auc_score, roc_curve
        out["auc"] = float(roc_auc_score(y, prob))
        fpr, tpr, _ = roc_curve(y, prob)
        idx = np.linspace(0, len(fpr) - 1, min(len(fpr), 60)).astype(int)
        out["roc"] = [[float(fpr[i]), float(tpr[i])] for i in idx]
    except Exception:
        pass
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}
