import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (apply_scaler, fit_scaler, make_sequences,
                                    split_groups)
from src.features.engineering import add_rolling_features
from src.features.rul import compute_rul


def _toy():
    rows = []
    for eid, n in [(1, 6), (2, 4)]:
        for c in range(1, n + 1):
            rows.append({"engine_id": eid, "cycle": c, "s": float(eid * 100 + c)})
    return pd.DataFrame(rows)


def test_rul_example_from_spec():
    df = pd.DataFrame({"engine_id": [1] * 192, "cycle": range(1, 193)})
    rul = compute_rul(df)
    assert rul[df.cycle == 100].iloc[0] == 92
    assert rul.iloc[-1] == 0


def test_rul_cap():
    df = pd.DataFrame({"engine_id": [1] * 200, "cycle": range(1, 201)})
    r = compute_rul(df, cap=125)
    assert r.max() == 125 and r.iloc[-1] == 0
    with pytest.raises(ValueError):
        compute_rul(df, cap=0)


def test_split_groups_disjoint_and_complete():
    s = split_groups(range(1, 101), 0.15, 0.15, seed=1)
    a, b, c = map(set, (s["train"], s["val"], s["test"]))
    assert not (a & b) and not (a & c) and not (b & c)
    assert len(a | b | c) == 100 and len(s["test"]) == 15 and len(s["val"]) == 15
    assert split_groups(range(1, 101), seed=1) == s  # reproductible


def test_scaler_fit_on_train_only():
    tr = pd.DataFrame({"s": [0.0, 10.0]})
    te = pd.DataFrame({"s": [20.0]})
    sc = fit_scaler(tr, ["s"])
    assert apply_scaler(te, sc, ["s"])["s"].iloc[0] == 2.0  # pas de refit sur test


def test_sequences_never_cross_engines_and_are_causal():
    df = _toy()
    X, y, ids = make_sequences(df, ["s"], target="s", window=3, pad=True)
    assert X.shape == (10, 3, 1)
    # dernière valeur de chaque fenêtre = valeur courante (aucun futur)
    assert np.allclose(X[:, -1, 0], y)
    # moteur 2, premier pas : fenêtre complétée par répétition de sa propre 1re mesure
    first2 = X[ids == 2][0, :, 0]
    assert np.allclose(first2, [201, 201, 201])
    # aucune valeur du moteur 1 (100-199) dans une fenêtre du moteur 2
    assert (X[ids == 2] > 200).all()


def test_sequences_no_pad_drops_early_steps():
    X, y, ids = make_sequences(_toy(), ["s"], "s", window=3, pad=False)
    assert len(X) == (6 - 2) + (4 - 2)
    assert np.allclose(X[0, :, 0], [101, 102, 103])


def test_rolling_is_causal():
    df = _toy()
    out = add_rolling_features(df, ["s"], window=3)
    e1 = out[out.engine_id == 1].sort_values("cycle")
    # moyenne au cycle 3 = moyenne des cycles 1..3 seulement
    assert e1.loc[e1.cycle == 3, "s_rmean3"].iloc[0] == pytest.approx(102.0)
    # modifier le futur ne change pas le passé
    df2 = df.copy(); df2.loc[(df2.engine_id == 1) & (df2.cycle == 6), "s"] = 9999
    out2 = add_rolling_features(df2, ["s"], window=3)
    assert out2.loc[(out2.engine_id == 1) & (out2.cycle == 3), "s_rmean3"].iloc[0] == pytest.approx(102.0)
