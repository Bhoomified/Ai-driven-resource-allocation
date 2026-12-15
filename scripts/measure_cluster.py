"""Read-only pod lifecycle export. Refuse any context except local kind-kubecast."""

import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def rows(pods, stamp):
    for pod in pods["items"]:
        meta = pod["metadata"]
        status = pod.get("status", {})
        conditions = {
            c["type"]: c.get("lastTransitionTime")
            for c in status.get("conditions", [])
            if c["status"] == "True"
        }
        yield [
            stamp,
            meta["uid"],
            meta["creationTimestamp"],
            conditions.get("PodScheduled"),
            status.get("startTime"),
            conditions.get("Ready"),
            status.get("phase"),
        ]


if __name__ == "__main__":
    if (
        subprocess.check_output(
            ["kubectl", "config", "current-context"], text=True
        ).strip()
        != "kind-kubecast"
    ):
        raise SystemExit("Expected kind-kubecast")
    with Path(sys.argv[1]).open("x") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["observed", "uid", "created", "scheduled", "started", "ready", "phase"]
        )
        for _ in range(120):
            result = subprocess.check_output(
                [
                    "kubectl",
                    "--context=kind-kubecast",
                    "-n",
                    "kubecast-demo",
                    "get",
                    "pods",
                    "-l",
                    "app=kubecast-app",
                    "-o",
                    "json",
                ]
            )
            writer.writerows(
                rows(json.loads(result), datetime.now(timezone.utc).isoformat())
            )
            file.flush()
            time.sleep(1)
