"""One service per process, fixed 80/20 read/write schedule."""

import hashlib
import os
import time
from contextlib import asynccontextmanager
import psycopg
import redis
from pymongo import MongoClient
from fastapi import FastAPI, Query
from phase3.storage import PORT

KIND = os.getenv("KC_SERVICE", "compute")
TABLE = "kc_service_v1"


@asynccontextmanager
async def lifespan(app):
    if KIND in ("postgres", "timescale"):
        app.state.db = psycopg.connect(
            host="127.0.0.1", user="postgres", port=PORT[KIND], autocommit=True
        )
        c = app.state.db
        with c.transaction():
            c.execute("select pg_advisory_xact_lock(17191)")
            c.execute(
                f"create table if not exists {TABLE}(i bigint primary key, v int)"
            )
            if KIND == "timescale":
                c.execute(
                    f"select create_hypertable('{TABLE}','i',chunk_time_interval=>1000::bigint,if_not_exists=>true)"
                )
            c.execute(
                f"insert into {TABLE} select i,i%17 from generate_series(0,999) i on conflict do nothing"
            )
    elif KIND == "mongo":
        app.state.db = MongoClient(
            "127.0.0.1", PORT[KIND], serverSelectionTimeoutMS=3000
        )
        docs = app.state.db.kc.docs
        for i in range(1000):
            docs.update_one({"_id": i}, {"$setOnInsert": {"v": i % 17}}, upsert=True)
    elif KIND == "redis":
        app.state.db = redis.Redis(port=PORT[KIND], socket_timeout=2)
        app.state.db.mset({f"kc:{i}": i % 17 for i in range(1000)})
    elif KIND != "compute":
        raise ValueError(KIND)
    yield
    if KIND != "compute":
        app.state.db.close()


app = FastAPI(lifespan=lifespan)


@app.get("/healthz")
def health():
    return {"kind": KIND}


@app.get("/work")
def work(i: int = Query(ge=0, le=1000000)):
    start = time.perf_counter()
    key = i % 1000
    write = i % 5 == 0
    db = getattr(app.state, "db", None)
    if KIND == "compute":
        hashlib.pbkdf2_hmac("sha256", str(i).encode(), b"benchmark", 12000)
    elif KIND == "postgres":
        if write:
            with db.transaction():
                db.execute(f"update {TABLE} set v=%s where i=%s", (i % 17, key))
        elif i % 2:
            db.execute(
                f"select a.v,b.v from {TABLE} a join {TABLE} b on b.i=(a.i+1)%1000 where a.i=%s",
                (key,),
            ).fetchone()
        else:
            db.execute(f"select v from {TABLE} where i=%s", (key,)).fetchone()
    elif KIND == "timescale":
        if write:
            db.execute(
                f"insert into {TABLE} values(%s,%s) on conflict(i) do update set v=excluded.v",
                (1000 + i, i % 17),
            )
        else:
            db.execute(
                f"select avg(v) from {TABLE} where i between %s and %s", (key, key + 30)
            ).fetchone()
    elif KIND == "mongo":
        docs = db.kc.docs
        if write:
            docs.insert_one({"v": i % 17, "trial": i})
        elif i % 2:
            docs.find_one({"_id": key})
        else:
            list(
                docs.aggregate(
                    [{"$match": {"_id": {"$lt": 1000}, "v": i % 17}}, {"$count": "n"}]
                )
            )
    elif KIND == "redis":
        if write:
            db.set(f"kc:{key}", i % 17)
        else:
            db.get(f"kc:{key if i % 7 else -1}")
    return dict(
        kind=KIND, write=write, operation_ms=(time.perf_counter() - start) * 1000
    )
