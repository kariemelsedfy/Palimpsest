#!/usr/bin/env python3
"""Local page for the rewriter: paste LLM text, press Rewrite, press Copy.

Runs only on this machine (127.0.0.1). Each paste becomes one Slurm job on the Bowdoin cluster (VPN must be on)
that runs rewrite.py with the trained Qwen3-8B adapter. The job's folder on the cluster, which holds your text,
is deleted as soon as the result has been fetched. Nothing is stored on this machine.

    python3 app/server.py            # opens http://127.0.0.1:8765
    PALIMPSEST_MOCK=1 python3 app/server.py   # fake cluster, for trying the page
"""
import base64, hashlib, http.server, json, os, pathlib, re, subprocess, tempfile, threading, time, uuid, webbrowser

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
HELPER = pathlib.Path(os.environ.get("PALIMPSEST_HPC_HELPER", REPO.parent / "video-persona-gen"))
MOCK = bool(os.environ.get("PALIMPSEST_MOCK"))
PORT = int(os.environ.get("PALIMPSEST_PORT", "8765"))
MAX_PASSAGES, MAX_WORDS = 20, 6000
SYNC = [("rewrite.py", REPO / "rewrite.py"), ("rhythm.py", REPO / "rhythm.py"),
        ("make_pairs.py", REPO / "make_pairs.py"), ("rewrite_job.slurm", HERE / "rewrite_job.slurm")]


def remote_root():
    if os.environ.get("PALIMPSEST_REMOTE_ROOT"):
        return os.environ["PALIMPSEST_REMOTE_ROOT"]
    for line in (HELPER / ".env.hpc.local").read_text().splitlines():      # only this one key is read
        if line.startswith("BOWDOIN_HPC_USER="):
            return f"/mnt/hpc/tmp/{line.split('=', 1)[1].strip().strip(chr(34) + chr(39))}/palimpsest"
    raise RuntimeError("set PALIMPSEST_REMOTE_ROOT")


# ------------------------------------------------------------------ text -> passages
def wc(s):
    return len(s.split())


def clean(text):
    text = re.sub(r"</?(bland|rewrite)>", "", text)
    text = re.sub(r"\*\*|__", "", text)
    text = re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+", "", text)
    text = re.sub(r"(?m)^[ \t]*[-*•][ \t]+", "", text)
    return re.sub(r"[ \t]+", " ", text.replace("\r", "")).strip()


ABBREV = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "jr.", "sr.", "prof.", "cf.", "e.g.", "i.e.", "ch.", "v.", "vv.", "vol.", "no.", "p.", "pp.", "c.", "ca."}


def split_sentences(par):
    parts = re.findall(r".*?[.!?][\"”’)]*(?=\s+[A-Z“\"(]|\s*$)", par, re.S)
    sents = []
    for x in (p.strip() for p in parts if p.strip()):
        if sents and sents[-1].split()[-1].lower() in ABBREV:
            sents[-1] += " " + x
        else:
            sents.append(x)
    if sum(wc(x) for x in sents) != wc(par):              # never lose words: fall back to the whole paragraph
        return [par]
    return sents


def split_long(par, target):
    sents = split_sentences(par)
    out, cur, n = [], [], 0
    for s in sents:
        if cur and n + wc(s) > target * 1.15:
            out.append(" ".join(cur)); cur, n = [], 0
        cur.append(s); n += wc(s)
    if cur:
        out.append(" ".join(cur))
    return out


def split_passages(text, target=220, hi=260, lo=100):
    """Passages of roughly the length the model was trained on (about 220 words)."""
    units = []
    for p in re.split(r"\n\s*\n", clean(text)):
        p = p.strip()
        if p:
            units += split_long(p, target) if wc(p) > hi else [p]
    out, cur, n = [], [], 0
    for u in units:
        if cur and n + wc(u) > hi:
            out.append("\n\n".join(cur)); cur, n = [], 0
        cur.append(u); n += wc(u)
        if n >= target:
            out.append("\n\n".join(cur)); cur, n = [], 0
    if cur:
        if out and n < lo and wc(out[-1]) + n <= hi * 1.15:
            out[-1] += "\n\n" + "\n\n".join(cur)
        else:
            out.append("\n\n".join(cur))
    return out


# ------------------------------------------------------------------ cluster access (credentials stay in the helper)
class ClusterError(Exception):
    pass


NOISE = re.compile(r"quantum|store now|upgraded", re.I)


def hpc(cmd, timeout=150):
    try:
        r = subprocess.run([str(HELPER / "scripts/run_bowdoin_hpc_command.sh"), "--command", cmd], cwd=HELPER,
                           capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ClusterError("The cluster did not answer. Is the VPN connected?")
    lines = [l.rstrip("\r") for l in (r.stdout + r.stderr).splitlines() if not NOISE.search(l)]
    return "\n".join(lines)


def upload(local, remote):
    try:
        r = subprocess.run([str(HELPER / "scripts/upload_to_bowdoin.sh"), "--local-path", str(local),
                            "--remote-path", remote, "--overwrite"], cwd=HELPER, capture_output=True, text=True,
                           timeout=180, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise ClusterError("Upload timed out. Is the VPN connected?")
    if r.returncode != 0 or "Uploaded" not in r.stdout:
        raise ClusterError("Upload to the cluster failed. Is the VPN connected?")


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def sync_code(root):
    """Make sure the cluster has the current scripts (the copy there may be older)."""
    out = hpc("cd %s && sha256sum %s 2>/dev/null; echo CHECKED" % (root, " ".join(n for n, _ in SYNC)))
    if "CHECKED" not in out:
        raise ClusterError("Could not reach the cluster. Is the VPN connected?")
    have = {l.split()[1]: l.split()[0] for l in out.splitlines() if re.match(r"^[0-9a-f]{64}\s+\S+$", l.strip())}
    for name, path in SYNC:
        if have.get(name) != sha(path):
            upload(path, f"{root}/{name}")


def fetch_text(root, rel):
    """Small text file from the cluster, scrambled in transit so the helper's output filter cannot drop lines."""
    out = hpc(f"echo BEGIN; base64 -w0 {root}/{rel} | tr A-Za-z N-ZA-Mn-za-m | fold -w 76; echo; echo END")
    body = out.split("BEGIN", 1)[-1].split("END", 1)[0]
    blob = re.sub(r"\s+", "", body).translate(str.maketrans(
        "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm", "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"))
    return base64.b64decode(blob).decode("utf-8") if blob else ""


# ------------------------------------------------------------------ jobs
JOBS, LOCK = {}, threading.Lock()


def setj(j, **kw):
    with LOCK:
        j.update(kw)


def run_mock(j, passages):
    for stage, msg, t in [("upload", "Uploading (mock)", 1), ("queued", "Waiting in the Slurm queue (mock)", 2),
                          ("running", "Running on a GPU (mock)", 3)]:
        setj(j, stage=stage, message=msg); time.sleep(t)
    res = [{"input": p, "text": p.replace(" the ", " the, ") if i % 4 != 3 else p,
            "status": "rewritten" if i % 4 != 3 else "original"} for i, p in enumerate(passages)]
    setj(j, stage="done", message="Done (mock)", result=res)


def run_cluster(j, passages):
    root = remote_root()
    jid = j["id"]
    job_dir = f"{root}/jobs/{jid}"
    sbatch_id = None
    try:
        setj(j, stage="upload", message="Checking the cluster has the current scripts")
        sync_code(root)
        hpc(f"mkdir -p {job_dir}")
        setj(j, message="Uploading your text")
        with tempfile.TemporaryDirectory() as td:
            f = pathlib.Path(td) / "in.jsonl"
            f.write_text("".join(json.dumps({"id": f"p{i}", "text": p}, ensure_ascii=False) + "\n"
                                 for i, p in enumerate(passages)), encoding="utf-8")
            upload(f, f"{job_dir}/in.jsonl")
        setj(j, message="Submitting the job")
        out = hpc(f"cd {root} && sbatch --parsable -J pal-rewrite -o {job_dir}/slurm.out "
                  f"--export=ALL,ROOT={root},JOB={jid} rewrite_job.slurm")
        m = re.search(r"^(\d+)", out, re.M)
        if not m:
            raise ClusterError("The cluster refused the job: " + out[-300:])
        sbatch_id = m.group(1)
        setj(j, slurm=sbatch_id)
        t0 = time.time()
        while True:
            if j.get("cancel"):
                hpc(f"scancel {sbatch_id}")
                setj(j, stage="cancelled", message="Cancelled"); return
            if time.time() - t0 > 40 * 60:
                raise ClusterError("Timed out after 40 minutes.")
            out = hpc(f"squeue -h -j {sbatch_id} -o %T; echo ---; test -f {job_dir}/out.jsonl && test -f {job_dir}/DONE && echo FINISHED")
            state = out.split("---")[0].strip().splitlines()
            if "FINISHED" in out:
                break
            if not state:                                  # left the queue without finishing
                log = hpc(f"tail -n 12 {job_dir}/slurm.out 2>/dev/null")
                raise ClusterError("The job ended without a result:\n" + log[-800:])
            s = state[0]
            setj(j, stage="queued" if s == "PENDING" else "running",
                 message="Waiting in the Slurm queue" if s == "PENDING"
                 else "Running on a GPU (loading the model, then 8 candidates per passage)")
            time.sleep(10)
        setj(j, stage="fetch", message="Fetching the result")
        rows = [json.loads(l) for l in fetch_text(root, f"jobs/{jid}/out.jsonl").splitlines() if l.strip()]
        by = {r["id"]: r for r in rows}
        res = []
        for i, p in enumerate(passages):
            r = by.get(f"p{i}")
            res.append({"input": p, "text": r["text"] if r else p, "status": r["status"] if r else "original"})
        setj(j, stage="done", message="Done", result=res)
    except ClusterError as e:
        setj(j, stage="error", message=str(e))
    except Exception as e:                                  # never leave the page hanging
        setj(j, stage="error", message=f"{type(e).__name__}: {e}")
    finally:
        try:
            hpc(f"rm -rf {job_dir}", timeout=60)           # your text does not stay on the cluster
        except Exception:
            pass


def start(text):
    passages = split_passages(text)
    if not passages:
        return None, "Paste some text first."
    if len(passages) > MAX_PASSAGES or wc(text) > MAX_WORDS:
        return None, f"Too long for one go: {len(passages)} passages / {wc(text)} words (limit {MAX_PASSAGES} / {MAX_WORDS})."
    with LOCK:
        if any(x["stage"] not in ("done", "error", "cancelled") for x in JOBS.values()):
            return None, "A job is already running. Wait for it or cancel it."
        j = {"id": uuid.uuid4().hex[:12], "stage": "upload", "message": "Starting", "n": len(passages),
             "t0": time.time(), "cancel": False}
        JOBS[j["id"]] = j
    threading.Thread(target=run_mock if MOCK else run_cluster, args=(j, passages), daemon=True).start()
    return j, None


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, (HERE / "index.html").read_bytes(), "text/html")
        m = re.fullmatch(r"/api/job/(\w+)", self.path)
        if m and m.group(1) in JOBS:
            j = dict(JOBS[m.group(1)]); j["elapsed"] = int(time.time() - j["t0"])
            return self.send(200, json.dumps(j))
        self.send(404, '{"error":"not found"}')

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/api/rewrite":
            j, err = start(data.get("text", ""))
            return self.send(400 if err else 200, json.dumps({"error": err} if err else {"job": j["id"], "passages": j["n"]}))
        m = re.fullmatch(r"/api/cancel/(\w+)", self.path)
        if m and m.group(1) in JOBS:
            JOBS[m.group(1)]["cancel"] = True
            return self.send(200, "{}")
        self.send(404, '{"error":"not found"}')


if __name__ == "__main__":
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"http://127.0.0.1:{PORT}  ({'MOCK cluster' if MOCK else 'Bowdoin cluster'})  Ctrl-C to stop", flush=True)
    if not os.environ.get("PALIMPSEST_NO_BROWSER"):
        threading.Timer(0.7, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
