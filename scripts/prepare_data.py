"""Download and convert all traces to data/processed/<name>.csv.

    python scripts/prepare_data.py                # Azure + NASA
    python scripts/prepare_data.py --only azure
    python scripts/prepare_data.py --synthetic    # fake Azure-format data, for testing the pipeline
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kubecast.config import load_config  # noqa: E402
from kubecast.io import (azure_app_series, download_azure, download_nasa, nasa_series,  # noqa: E402
                         save_trace, synthetic_azure)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["azure", "nasa"])
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    cfg = load_config()

    if args.only in (None, "azure"):
        a = cfg["traces"]["azure"]
        raw = synthetic_azure("data/raw/azure_synthetic") if args.synthetic else download_azure(a["raw_dir"])
        for name, df in azure_app_series(raw, a["n_apps"], a["trigger"], a["min_active"]).items():
            print("wrote", save_trace(df, name))
    if args.only in (None, "nasa") and not args.synthetic:
        n = cfg["traces"]["nasa"]
        df = nasa_series(download_nasa(n["raw_dir"]))
        print("wrote", save_trace(df, "nasa"))


if __name__ == "__main__":
    main()
