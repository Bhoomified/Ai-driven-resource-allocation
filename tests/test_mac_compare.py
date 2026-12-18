import json
import pytest
from scripts import mac_compare as m


@pytest.mark.parametrize("policy", ["ridge", "hpa"])
def test_paired_trial(tmp_path, monkeypatch, policy):
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    ticks = iter(range(0, 900, 15))
    monkeypatch.setattr(m.time, "time", lambda: next(ticks))
    counts = m.workload(tmp_path)
    calls = []
    i = 0

    def fake(*a, data=None):
        nonlocal i
        calls.append(a)
        if data:
            assert "kubecast-demo" not in data
        if "hpa" in a:
            return json.dumps(dict(status=dict(currentMetrics=[1])))
        if "get" in a:
            return json.dumps(dict(spec=dict(replicas=1), status=dict(readyReplicas=1)))
        if "cat" in a:
            return "status,step,latency_ms\n" + "".join(
                f"200,{j},12\n" * n for j, n in enumerate(counts)
            )
        if "exec" in a:
            value = sum(counts[: max(i - 1, 0)])
            i += 1
            return str(value)
        if "logs" in a and i >= 26:
            return "done, results in"
        return ""

    result = m.trial(fake, policy, tmp_path / policy, counts, tmp_path / "trace.csv")
    assert result["successful"] == sum(counts)
    assert any("scale" in a for a in calls) == (policy == "ridge")
    assert calls[-1][:3] == ("delete", "namespace", calls[0][2])


def test_metrics_opt_in():
    with pytest.raises(RuntimeError, match="install-metrics"):
        m.metrics(lambda *args: "", False)
