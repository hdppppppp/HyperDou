"""Benchmark harness only, not a replacement for the production API."""
import asyncio
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from worker import command, initialize

WORKERS = int(os.environ.get("BENCH_WORKERS", "2"))
THREADS = int(os.environ.get("BENCH_THREADS", "1"))


def resources():
    root = Path("/sys/fs/cgroup")
    def read(name):
        path = root / name
        return path.read_text().strip() if path.exists() else ""
    return {"cpu_stat": {line.split()[0]: int(line.split()[1]) for line in read("cpu.stat").splitlines()},
            "memory_current": int(read("memory.current") or 0),
            "memory_peak": int(read("memory.peak") or 0),
            "memory_events": read("memory.events"), "cpu_max": read("cpu.max"),
            "cpu_set": read("cpuset.cpus.effective"), "memory_max": read("memory.max")}


@asynccontextmanager
async def lifespan(app):
    app.state.pools = [ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"),
                                         initializer=initialize, initargs=(THREADS,)) for _ in range(WORKERS)]
    app.state.pending = [0] * WORKERS
    loop = asyncio.get_running_loop()
    await asyncio.gather(*(loop.run_in_executor(pool, command, "state", 0) for pool in app.state.pools))
    yield
    for pool in app.state.pools:
        pool.shutdown(wait=True, cancel_futures=True)


app = FastAPI(lifespan=lifespan)


class Step(BaseModel):
    table: int = Field(ge=0, le=511)


@app.get("/healthz")
async def health():
    return {"ready": True, "workers": WORKERS, "threads": THREADS,
            "pending": app.state.pending, "resources": resources()}


@app.post("/v1/step")
async def step(body: Step):
    index = body.table % WORKERS
    if app.state.pending[index] >= 17:
        raise HTTPException(503, "bounded benchmark queue is full")
    app.state.pending[index] += 1
    try:
        return await asyncio.get_running_loop().run_in_executor(app.state.pools[index], command, "step", body.table)
    finally:
        app.state.pending[index] -= 1


@app.post("/control/{operation}")
async def control(operation: str, seconds: int = 20):
    if operation not in ("compute", "verify", "reset", "state") or not 1 <= seconds <= 30:
        raise HTTPException(422, "invalid benchmark control")
    if any(app.state.pending):
        raise HTTPException(409, "finish active requests first")
    loop = asyncio.get_running_loop()
    result = await asyncio.gather(*(loop.run_in_executor(pool, command, operation, seconds) for pool in app.state.pools))
    return {"results": result, "resources": resources()}
