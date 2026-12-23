"""Zeus: local notebook server. Run: TALOS_PATH=/path/to/talos python server.py"""
import os, re, sys, queue, socket, logging, time, secrets, shutil, subprocess, threading
from pathlib import Path
import nbformat, psutil, uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from jupyter_client.manager import start_new_kernel

HERE = Path(__file__).parent; WS = HERE / "workspace"; WS.mkdir(exist_ok=True)
TALOS = Path(os.environ.get("TALOS_PATH", HERE.parent / "talos")).resolve()
sys.path.insert(0, str(TALOS))
TOKEN = secrets.token_urlsafe(24)
km = kc = None; gen_id = 0
def start_kernel():
    global km, kc, gen_id
    km, kc = start_new_kernel(cwd=str(WS), env={**os.environ, "PYTHONPATH": f"{TALOS}{os.pathsep}{TALOS/'notebooks'}"}); gen_id += 1
def stop_kernel():
    global km, gen_id
    if km: km.shutdown_kernel(now=True); km = None; gen_id += 1
start_kernel()
lock = threading.Lock(); control = threading.Lock(); running = 0; models = {}
CS = os.environ.get("CODESPACE_NAME")
PUBLIC = f"{CS}-8765.{os.environ.get('GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN', 'app.github.dev')}" if CS else None
log = logging.getLogger("uvicorn.error")
app = FastAPI()
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"] + ([PUBLIC] if PUBLIC else []))

@app.middleware("http")
async def auth(r: Request, nxt):
    # this server executes code, so every API call needs the per-launch token
    if r.url.path.startswith("/api/") and r.headers.get("x-token") != TOKEN:
        log.warning("401 %s %s: missing or stale token", r.method, r.url.path)
        return JSONResponse({"detail": "Open the URL printed by server.py"}, 401)
    res = await nxt(r)
    if res.status_code >= 400: log.warning("%s %s %s", res.status_code, r.method, r.url.path)
    return res

@app.get("/")
def index(): return FileResponse(HERE / "index.html")

@app.post("/api/run")
def run(b: dict):
    global running
    out, count, status = [], None, "ok"
    with lock:
        if not km or not km.is_alive(): raise HTTPException(409, "Kernel is not running. Press start.")
        client, mine, running = kc, gen_id, 1
        try:
            dry = not b.get("telemetry", False)
            client.execute(f"for _n in ('tracker','metrics_sync'):\n    if _n in globals(): globals()[_n].dry_run={dry}", silent=True, store_history=False)
            mid = client.execute(b["code"], allow_stdin=False)
            while True:
                try: m = client.get_iopub_msg(timeout=0.5)
                except queue.Empty:
                    if gen_id != mine or not km.is_alive():
                        status = "error"; out.append({"output_type": "stream", "name": "stderr", "text": "Kernel stopped or died."}); break
                    continue
                if m["parent_header"].get("msg_id") != mid: continue
                t, c = m["msg_type"], m["content"]
                if t == "status" and c["execution_state"] == "idle": break
                if t == "execute_input": count = c["execution_count"]
                elif t == "stream": out.append({"output_type": t, "name": c["name"], "text": c["text"]})
                elif t in ("execute_result", "display_data"):
                    o = {"output_type": t, "data": c["data"], "metadata": c["metadata"]}
                    if t == "execute_result": o["execution_count"] = c["execution_count"]
                    out.append(o)
                elif t == "error":
                    status = "error"; out.append({"output_type": t, **{k: c[k] for k in ("ename", "evalue", "traceback")}})
        finally: running = 0
    if status == "error": log.warning("cell failed: %s", out[-1].get("ename") or out[-1].get("text") if out else "no detail")
    return {"outputs": out, "count": count, "status": status}

@app.post("/api/kernel/{action}")
def kernel(action: str):
    if action not in ("start", "stop", "restart", "interrupt"): raise HTTPException(404)
    with control:
        if action == "interrupt":
            if km: km.interrupt_kernel()
        elif action == "start":
            if not km or not km.is_alive(): stop_kernel(); start_kernel()
        else:
            stop_kernel()
            if action == "restart": start_kernel()
    return {}

@app.exception_handler(Exception)
def failed(r, e):
    log.error("%s failed", r.url.path, exc_info=e); return JSONResponse({"detail": f"{type(e).__name__}: {e}"}, 500)

@app.delete("/api/notebooks/{name}")
def delete(name: str): path(name).unlink(missing_ok=True); return {}

@app.post("/api/notebooks/{name}/rename")
def rename(name: str, b: dict):
    new = path(b["to"])
    if new.exists(): raise HTTPException(409, "That name is already used")
    path(name).rename(new); return {}

@app.get("/api/talos")
def talos():
    try:
        import torch; version, cuda = torch.__version__, torch.cuda.is_available()
    except ImportError: version, cuda = None, False
    return {"repo": (TALOS / "model").is_dir(), "torch": version, "cuda": cuda,
            "checkpoints": [str(p) for d in (TALOS, WS) for p in d.rglob("*.pt")][:50],
            "loaded": [k[0] for k in models]}

@app.post("/api/unload")
def unload(): models.clear(); return {}

def path(name):
    if not re.fullmatch(r"[\w\- ]+\.ipynb", name): raise HTTPException(400, "Use a plain name ending in .ipynb")
    return WS / name

@app.get("/api/notebooks")
def notebooks(): return sorted(p.name for p in WS.glob("*.ipynb"))

@app.get("/api/notebooks/{name}")
def load(name: str): return nbformat.read(path(name), as_version=4)

@app.put("/api/notebooks/{name}")
def save(name: str, nb: dict):
    p = path(name); tmp = p.with_suffix(".tmp"); nbformat.write(nbformat.from_dict(nb), tmp); tmp.replace(p); return {}

@app.get("/api/system")
def system():
    gpu = None
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True)
        if r.returncode == 0: gpu = r.stdout.splitlines()[0].split(", ")
    return {"CPU": f"{psutil.cpu_percent()}%", "RAM": f"{psutil.virtual_memory().percent}%",
            "Disk": f"{psutil.disk_usage(str(WS)).percent}%",
            "GPU": f"{gpu[0]}%" if gpu else "unavailable", "GPU temp": f"{gpu[1]} °C" if gpu else "unavailable",
            "VRAM": f"{gpu[2]} / {gpu[3]} MiB" if gpu else "unavailable",
            "Kernel": "stopped" if not km else "dead" if not km.is_alive() else "busy" if running else "idle"}

app.mount("/vendor", StaticFiles(directory=HERE / "vendor"))

PRESETS = ["tiny", "tiny_1m", "tiny_10m"]
MODES = ["baseline", "T1 disk tier", "TALL", "TALLX1"]

@app.post("/api/generate")
def generate(b: dict):
    import torch
    from configs import presets
    from model import TalosGPT
    from inference.generate import prefill, decode_step, top_p_filter
    from experiments.ddm_kv_cache import DiskTieredKVCache
    from experiments.ddm_kv_tier_opt import OptimizedTieredKVCache, CONDITION_FLAGS
    from experiments.x2c.caches import Tallx1ControlCache
    name, mode, ck = b["preset"], b["mode"], b.get("checkpoint", "").strip()
    if name not in PRESETS or mode not in MODES: raise HTTPException(400, "Unsupported preset or DDM mode")
    key = (name, ck)
    if key not in models:
        torch.manual_seed(0)
        m = TalosGPT(getattr(presets, f"{name}_config")())
        if ck:
            s = torch.load(ck, map_location="cpu", weights_only=True)
            m.load_state_dict(s.get("model", s))
        models.clear(); models[key] = m.eval()
    m = models[key]
    ids = [int(x) for x in re.findall(r"\d+", b["prompt"])]
    n, temp, p = int(b["max"]), float(b["temperature"]), float(b["top_p"])
    if not ids or max(ids) >= m.config.vocab_size or n < 1 or len(ids) + n > m.config.max_seq_len or not 0 < p <= 1 or temp < 0:
        raise HTTPException(400, "Check token IDs, length (max 512 total), temperature and top-p")
    if mode == "baseline": cache = m.new_cache(1, torch.device("cpu"), torch.float32)
    elif mode == "T1 disk tier": cache = DiskTieredKVCache.for_model(m)
    else:
        cls = Tallx1ControlCache if mode == "TALLX1" else OptimizedTieredKVCache
        cache = cls.for_model_optimized(m, block_size=64, sync=True, **CONDITION_FLAGS["TALL"])
    def pick(z):
        z = z.reshape(-1, z.shape[-1])[-1:]
        if temp == 0: return z.argmax(-1, keepdim=True)
        return torch.multinomial(top_p_filter(z / temp, p).softmax(-1), 1)
    try:
        with torch.inference_mode():
            t0 = time.perf_counter()
            logits, cache = prefill(m, torch.tensor([ids]), cache)
            tok = pick(logits); ttft = time.perf_counter() - t0
            out = [tok.item()]
            for i in range(n - 1):
                tok = pick(decode_step(m, cache, tok, len(ids) + i)); out.append(tok.item())
            total = time.perf_counter() - t0
        kv = getattr(cache, "persistent_kv_bytes", None)
        kv = kv() if callable(kv) else kv
    finally:
        if hasattr(cache, "close"): cache.close()
    return {"tokens": out, "mode": mode, "untrained": not ck, "ttft_ms": round(ttft * 1000, 2),
            "tokens_per_s": round(n / total, 1),
            "decode_tokens_per_s": round((n - 1) / max(total - ttft, 1e-9), 1) if n > 1 else None,
            "persistent_kv_bytes": kv if kv is not None else "unavailable"}

if __name__ == "__main__":
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try: probe.bind(("127.0.0.1", 8765))
        except OSError:
            stop_kernel()
            sys.exit("Port 8765 is in use, probably by an older Zeus server. Run: pkill -f 'python server.py'")
    base = f"https://{PUBLIC}" if PUBLIC else "http://127.0.0.1:8765"
    print(f"\n  Open {base}/?t={TOKEN}\n", flush=True)
    try: uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
    finally: stop_kernel()
