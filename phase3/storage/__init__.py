"""Local-only experiment stores. Each invocation uses a fresh table."""

import json
import sqlite3
import uuid
import httpx
import duckdb
import psycopg
from phase3.datasets import ROOT

PORT = json.loads((ROOT / "configs/storage/local.json").read_text())


def metadata(folder):
    with sqlite3.connect(folder / "metadata.sqlite") as db:
        db.execute(
            "create table if not exists artifacts (name text primary key, body text)"
        )
        for f in [*folder.glob("*.json"), *folder.glob("*.csv")]:
            db.execute(
                "insert or replace into artifacts values(?,?)", (f.name, f.read_text())
            )


class Store:
    def __init__(self, engine, folder):
        self.engine = engine
        self.name = "kc" + uuid.uuid4().hex
        self.file = folder / (self.name + ".db")
        self.open()
        if engine == "influx":
            self.query("CREATE DATABASE " + self.name)
            self.version = self.db.get("/ping").headers.get("x-influxdb-version")
            return
        if engine == "timescale":
            self.db.execute("create extension if not exists timescaledb")
        self.db.execute(
            f"create table {self.name}(ts bigint primary key, demand double precision, forecast double precision)"
        )
        if engine == "timescale":
            self.db.execute(
                f"select create_hypertable('{self.name}','ts',chunk_time_interval=>86400::bigint)"
            )
        self.db.commit()
        self.version = {
            "sqlite": sqlite3.sqlite_version,
            "duckdb": duckdb.__version__,
        }.get(engine)
        if engine in ("postgres", "timescale"):
            self.version = self.db.execute("show server_version").fetchone()[0]
        if engine == "timescale":
            self.version = self.db.execute(
                "select extversion from pg_extension where extname='timescaledb'"
            ).fetchone()[0]

    def open(self):
        if self.engine == "sqlite":
            self.db = sqlite3.connect(self.file)
        elif self.engine == "duckdb":
            self.db = duckdb.connect(str(self.file), config={"threads": 2})
        elif self.engine == "influx":
            self.db = httpx.Client(
                base_url=f"http://127.0.0.1:{PORT['influx']}", trust_env=False
            )
        else:
            self.db = psycopg.connect(
                host="127.0.0.1",
                port=PORT[self.engine],
                user="postgres",
                connect_timeout=3,
            )

    def query(self, q):
        r = self.db.post("/query", params=dict(db=self.name, q=q))
        r.raise_for_status()
        result = r.json()["results"][0]
        if "error" in result:
            raise ValueError(result["error"])
        return result.get("series")

    def put(self, rows):
        if self.engine == "influx":
            data = "\n".join(
                f"telemetry demand={y},forecast={p} {t}" for t, y, p in rows
            )
            self.db.post(
                "/write", params=dict(db=self.name, precision="s"), content=data
            ).raise_for_status()
            return
        params = "%s,%s,%s" if self.engine in ("postgres", "timescale") else "?,?,?"
        cur = self.db.cursor()
        cur.executemany(f"insert into {self.name} values ({params})", rows)
        if self.engine != "duckdb":
            self.db.commit()
        cur.close()

    def aggregate(self, start, end):
        if self.engine == "influx":
            result = self.query(
                f"SELECT count(demand),mean(demand) FROM telemetry WHERE time >= {start}s and time < {end}s"
            )
            return tuple(result[0]["values"][0][1:])
        return self.db.execute(
            f"select count(*),avg(demand) from {self.name} where ts >= {int(start)} and ts < {int(end)}"
        ).fetchone()

    def close(self):
        self.db.close()
