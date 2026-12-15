"""Which epoch a saved checkpoint comes from, and its metrics.
"""


from __future__ import annotations

from typing import Any


def checkpoint_epoch_info(ckpt: Any) -> dict[str, Any]:
    """Which epoch a saved checkpoint (best.pt / last.pt) comes from.

    ultralytics resets ckpt["epoch"] to -1 when it finalizes the file, and
    ``train_results`` is overwritten with the *full* results.csv. What stays
    specific to the file is ``train_metrics`` — the validation metrics of the
    epoch the weights come from — so the epoch is the results.csv row whose
    P / R / mAP50 / mAP50-95 match them (first match, as ultralytics keeps the
    first best).
    """
    if not isinstance(ckpt, dict):
        return {}
    out: dict[str, Any] = {}
    keys = (("metrics/precision(B)", "precision"), ("metrics/recall(B)", "recall"),
            ("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50_95"))
    tm = ckpt.get("train_metrics") or {}
    target: dict[str, float] = {}
    for key, name in keys:
        try:
            if tm.get(key) is not None:
                target[key] = float(tm[key])
                out[name] = round(target[key], 4)
        except (TypeError, ValueError):
            pass
    tr = ckpt.get("train_results") or {}
    if isinstance(tr, dict) and tr.get("epoch") and target:
        try:
            cols = {k: tr[k] for k in target if k in tr}
            if cols:
                diffs = [sum(abs(float(cols[k][i]) - target[k]) for k in cols) for i in range(len(tr["epoch"]))]
                i = min(range(len(diffs)), key=lambda j: (round(diffs[j], 4), j))
                if diffs[i] < 1e-3 * len(cols):
                    out["saved_epoch"] = int(tr["epoch"][i])
                out["epochs_run"] = len(tr["epoch"])
        except (TypeError, ValueError, IndexError):
            pass
    ta = ckpt.get("train_args") or {}
    if ta.get("epochs"):
        out["epochs_planned"] = ta.get("epochs")
    return out
