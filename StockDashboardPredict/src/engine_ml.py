"""Machine-learning engine.

Gradient boosting on technical features, predicting the forward `horizon`-day
log return. Two things matter for this not to be self-deception:

  * The target is forward-looking, so the last `horizon` rows have no label and
    must be dropped from training. Forgetting this leaks the future into the fit.
  * Scoring uses TimeSeriesSplit, never a random split. A random split lets the
    model train on Thursday to predict Wednesday, which flatters it enormously.

The CV residual spread is what generates the confidence band - the point
estimate on its own would imply a precision the model does not have.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

from .config import HORIZON_DAYS, RANDOM_SEED
from .engine_stat import future_business_days
from .indicators import FEATURE_COLUMNS

MIN_TRAIN_ROWS = 250


def _build_xy(feat: pd.DataFrame, horizon: int):
    close = feat["Close"].astype(float)
    target = np.log(close.shift(-horizon) / close)
    cols = [c for c in FEATURE_COLUMNS if c in feat.columns]
    frame = feat[cols].copy()
    frame["__y"] = target
    frame = frame.replace([np.inf, -np.inf], np.nan)
    # keep rows with a usable label; features may still hold a few NaNs, which
    # HistGradientBoostingRegressor handles natively
    labelled = frame.dropna(subset=["__y"])
    labelled = labelled.dropna(thresh=len(cols) - 2, subset=cols)
    X = labelled[cols]
    y = labelled["__y"]
    return X, y, cols


def project(
    feat: pd.DataFrame,
    horizon: int = HORIZON_DAYS,
    seed: int = RANDOM_SEED,
) -> dict | None:
    """`feat` must already have indicators attached (indicators.add_indicators)."""
    if feat is None or len(feat) < MIN_TRAIN_ROWS + horizon:
        return None

    X, y, cols = _build_xy(feat, horizon)
    if len(X) < MIN_TRAIN_ROWS:
        return None

    model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=25,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )

    # walk-forward CV for an honest error estimate
    n_splits = min(5, max(2, len(X) // 200))
    oof_pred, oof_true, r2_scores = [], [], []
    try:
        splitter = TimeSeriesSplit(n_splits=n_splits, gap=horizon)
        for train_idx, test_idx in splitter.split(X):
            m = HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.05, max_depth=4,
                min_samples_leaf=25, l2_regularization=1.0,
                early_stopping=False, random_state=seed,
            )
            m.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = m.predict(X.iloc[test_idx])
            actual = y.iloc[test_idx].to_numpy()
            oof_pred.append(pred)
            oof_true.append(actual)
            ss_res = float(np.sum((actual - pred) ** 2))
            ss_tot = float(np.sum((actual - actual.mean()) ** 2))
            if ss_tot > 0:
                r2_scores.append(1.0 - ss_res / ss_tot)
    except Exception:
        pass

    if oof_pred:
        pred_all = np.concatenate(oof_pred)
        true_all = np.concatenate(oof_true)
        resid = true_all - pred_all
        resid_std = float(np.std(resid))
        # directional accuracy on out-of-fold predictions only
        hit_rate = float(np.mean(np.sign(pred_all) == np.sign(true_all)))
    else:
        resid_std = float(y.std())
        hit_rate = float("nan")

    cv_r2 = float(np.mean(r2_scores)) if r2_scores else float("nan")
    if not np.isfinite(resid_std) or resid_std <= 0:
        resid_std = float(y.std()) or 0.05

    model.fit(X, y)

    latest = feat[cols].iloc[[-1]].replace([np.inf, -np.inf], np.nan)
    pred_log = float(model.predict(latest)[0])
    # cap: a 10-day model has no business predicting a 40% move
    pred_log = float(np.clip(pred_log, -0.25, 0.25))

    p0 = float(feat["Close"].iloc[-1])
    target = p0 * float(np.exp(pred_log))

    # interpolate a straight path from today to the target, with bands that
    # widen as sqrt(t) the way uncertainty actually accumulates
    steps = np.arange(1, horizon + 1)
    path = p0 * np.exp(pred_log * steps / horizon)
    widen = resid_std * np.sqrt(steps / horizon)

    importances = {}
    try:
        from sklearn.inspection import permutation_importance
        pi = permutation_importance(
            model, X.tail(250), y.tail(250), n_repeats=5,
            random_state=seed, scoring="neg_mean_squared_error",
        )
        importances = dict(sorted(
            zip(cols, pi.importances_mean), key=lambda kv: kv[1], reverse=True
        )[:8])
    except Exception:
        pass

    return {
        "engine": "ml",
        "last_price": p0,
        "horizon": horizon,
        "dates": future_business_days(feat.index[-1], horizon),
        "median": path,
        "p10": path * np.exp(-1.2816 * widen),
        "p90": path * np.exp(1.2816 * widen),
        "p2_5": path * np.exp(-1.96 * widen),
        "p97_5": path * np.exp(1.96 * widen),
        "target": target,
        "expected_return": float(target / p0 - 1.0),
        "low_95": float(target * np.exp(-1.96 * resid_std)),
        "high_95": float(target * np.exp(1.96 * resid_std)),
        "cv_r2": cv_r2,
        "hit_rate": hit_rate,
        "resid_std": resid_std,
        "n_train": int(len(X)),
        "importances": importances,
    }
