from pathlib import Path


def test_standalone_matches_served_dashboard():
    root = Path(__file__).resolve().parents[1]
    standalone = (root / "KubeCast_Dashboard.html").read_bytes()
    assert standalone == (root / "results/phase3/dashboard.html").read_bytes()
    assert b"cost_ratio" not in standalone
    assert b"Research Lab" in standalone
    assert b"Kubernetes Results" in standalone
