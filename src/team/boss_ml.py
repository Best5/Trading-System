"""ИИ-модуль главного босса: meta-labeling с ежемесячным переобучением (walk-forward).

Идея (M. López de Prado, «Advances in Financial Machine Learning», гл. 3):
стратегия решает «куда», модель решает «стоит ли» — оценивает вероятность,
что сигнал закроется в плюс, по признакам рынка на момент сигнала.

Без заглядывания вперёд: прогноз для сигналов месяца M строится моделью,
обученной только на сделках, которые ЗАКРЫЛИСЬ до начала месяца M.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


def walk_forward_proba(feats: pd.DataFrame, label: pd.Series, sig_time: pd.Series, exit_time: pd.Series,
                       strat_id: pd.Series, min_train: int = 300, start: str = "2022-07-01",
                       params: dict | None = None) -> pd.Series:
    """Вероятность выигрыша для каждого сигнала (NaN, пока данных мало)."""
    params = params or dict(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                            l2_regularization=1.0, random_state=0)
    X = feats.copy()
    X["strat"] = strat_id.astype("category").cat.codes
    y = label.astype(int).to_numpy()
    st = pd.to_datetime(sig_time, utc=True)
    et = pd.to_datetime(exit_time, utc=True)
    out = pd.Series(np.nan, index=feats.index)
    months = pd.date_range(pd.Timestamp(start, tz="UTC"), st.max() + pd.offsets.MonthBegin(1), freq="MS")
    cat_idx = [X.columns.get_loc("strat"), X.columns.get_loc("weekday")]
    for m0, m1 in zip(months[:-1], months[1:]):
        tr = (et < m0).to_numpy()
        te = ((st >= m0) & (st < m1)).to_numpy()
        if tr.sum() < min_train or te.sum() == 0:
            continue
        model = HistGradientBoostingClassifier(categorical_features=cat_idx, **params)
        model.fit(X[tr], y[tr])
        out[te] = model.predict_proba(X[te])[:, 1]
    return out
