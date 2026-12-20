import numpy as np
import pytest

from kubecast.conformal import OneSidedConformal, aci_stream
from kubecast.config import load_config
from kubecast.drift import PageHinkley
from kubecast.interfaces import H, QUANTILES, quantile_at
from kubecast.io import azure_app_series, read_forecasts, synthetic_azure, write_forecasts
from kubecast.policies.rules import HPA, Newsvendor, Oracle
from kubecast.sim import ClusterEnv, run_policy, summarize

CFG = load_config()


def test_azure_pipeline(tmp_path):
    raw = synthetic_azure(tmp_path, n_apps=4, days=2)
    out = azure_app_series(raw, n_apps=2, days=2)
    assert len(out) == 2
    df = next(iter(out.values()))
    assert len(df) == 2 * 1440 and (df["y"] >= 0).all()


def test_forecast_file_roundtrip(tmp_path):
    y = np.arange(100, dtype=float)
    o = np.arange(10, 20)
    Q = np.random.rand(len(o), H, len(QUANTILES))
    p = write_forecasts(tmp_path / "f.parquet", o, Q, y)
    o2, Q2 = read_forecasts(p)
    assert (o2 == o).all() and np.allclose(Q2, Q, atol=1e-6)


def test_split_conformal_hits_target_coverage():
    rng = np.random.default_rng(0)
    n = 4000
    y = rng.normal(size=(n, H)) + 10               # counts are never negative
    Q = np.full((n, H, len(QUANTILES)), 10.0)       # a useless model: always 10
    c = OneSidedConformal().fit(Q[:2000], y[:2000])
    Qc = c.apply(Q[2000:])
    for k, tau in enumerate(QUANTILES):
        assert abs(np.mean(y[2000:] <= Qc[..., k]) - tau) < 0.03


def test_aci_recovers_after_shift():
    rng = np.random.default_rng(1)
    y = np.concatenate([rng.normal(size=3000), rng.normal(size=3000) + 3]) + 10
    origins = np.arange(len(y) - H)
    Q = np.full((len(origins), H, len(QUANTILES)), 10.0)
    Qc = aci_stream(y, origins, Q, gamma=0.02, window=500)
    k = QUANTILES.index(0.9)
    late = y[origins[-1500:] + 1] <= Qc[-1500:, 0, k]
    assert abs(late.mean() - 0.9) < 0.05


def test_page_hinkley_detects_shift_not_noise():
    rng = np.random.default_rng(2)
    ph = PageHinkley(0.005, 5.0)
    assert not any(ph.update(x) for x in np.abs(rng.normal(0, 0.1, 2000)))
    assert any(ph.update(x) for x in np.abs(rng.normal(1.0, 0.1, 200)))


def test_quantile_interpolation():
    Q = np.array(QUANTILES, dtype=float)
    assert np.isclose(quantile_at(Q, 0.9), 0.9)
    assert np.isclose(quantile_at(Q, 0.85), 0.85)


@pytest.fixture
def trace():
    t = np.arange(3 * 1440)
    return np.round(200 + 150 * np.sin(2 * np.pi * t / 1440)).astype(float)


def test_oracle_beats_hpa(trace):
    mu = ClusterEnv.mu_for_trace(trace, 8)
    res = {}
    for pol in (HPA(), Oracle(trace)):
        env = ClusterEnv(trace, CFG, mu, 9.0, {}, seed=0)
        res[pol.name] = summarize(run_policy(env, pol, 1440, 2880))
    assert res["oracle"]["slo_violation_pct"] <= res["hpa_70"]["slo_violation_pct"]


def test_newsvendor_tau_and_reactive_floor(trace):
    nv = Newsvendor(cost_ratio=9.0)
    assert abs(nv.tau - 0.9) < 1e-9
    obs = {"y": 500.0, "mu": 100.0, "forecast": None, "d": 2, "target": 1, "min": 1, "max": 20}
    assert nv.decide(obs) == 5


def test_qagent_untrained_follows_rule(trace):
    from models.qlearning.src.qlearn import QAgent
    mu = ClusterEnv.mu_for_trace(trace, 8)
    a = summarize(run_policy(ClusterEnv(trace, CFG, mu, 9.0, {}, 0), QAgent(9.0), 1440, 2880))
    b = summarize(run_policy(ClusterEnv(trace, CFG, mu, 9.0, {}, 0), Newsvendor(9.0), 1440, 2880))
    assert abs(a["avg_pods"] - b["avg_pods"]) < 1.0


def test_chronos_wrapper_quantile_mapping():
    import torch
    from models.chronos.src.chronos_model import BOLT_LEVELS, ChronosBolt

    class FakePipe:
        def predict_quantiles(self, inputs, prediction_length, quantile_levels):
            B = len(inputs)
            q = torch.tensor(quantile_levels).repeat(B, prediction_length, 1) * 100   # q_tau = 100 * tau
            return q, q.mean(-1)

    m = ChronosBolt.__new__(ChronosBolt)
    m.pipe, m.context, m.batch = FakePipe(), 64, 8
    Q = m.predict_batch(np.arange(200.0), None, np.array([50, 60, 70]))
    assert Q.shape == (3, H, len(QUANTILES))
    assert np.allclose(Q[0, 0], [10, 50, 75, 90, 90, 90])   # 0.95 / 0.98 start from q90, conformal adds the rest
    assert BOLT_LEVELS[-1] == 0.9


def test_features_v2_slice_invariance():
    """LightGBM v2 features only look back ~3 days, so slicing history must not change them."""
    import pandas as pd
    from kubecast.features_v2 import long_format_v2
    rng = np.random.default_rng(0)
    n = 6 * 1440
    y = rng.poisson(100 + 50 * np.sin(np.arange(n) / 1440 * 2 * np.pi)).astype(float)
    ts = pd.date_range("2019-07-15", periods=n, freq="min")
    o = np.arange(5 * 1440, 5 * 1440 + 30)
    X1, *_ = long_format_v2(y, ts, o, 10)
    lo = o.min() - 4500
    X2, *_ = long_format_v2(y[lo:], ts[lo:], o - lo, 10)
    assert np.allclose(X1.to_numpy(float), X2.to_numpy(float), equal_nan=True)


def test_brain_step_scales_up_with_load():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "system" / "brain"))
    from engine import Brain, SeasonalFallback
    b = Brain(SeasonalFallback(), capacity_per_pod=100)
    out = None
    for i in range(70):
        out = b.step(f"2019-07-15 00:{i % 60:02d}", 150 + 20 * i, b.current)
    assert out["tau"] == 0.90 and "cost_ratio" not in out
    assert out["desired"] >= 15 and out["forecast"] is not None


def test_portable_dashboard_uses_direct_quantiles():
    import json
    from phase3.console import render

    html = render("<main>Research Lab</main>")
    payload = html.split("window.KUBECAST_EMBED=", 1)[1].split(";</script>", 1)[0]
    data = json.loads(payload)
    assert all(set(trace["policies"]) == {"75", "90", "95"} for trace in data["traces"].values())
    assert "cost_ratio" not in html and "COST LEDGER" not in html
    assert data["comparison"]["ridge"]["attempts"] == 1113
    assert data["research"].endswith("Research Lab</main>")
