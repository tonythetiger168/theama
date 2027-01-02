"""Private, opt-in local Wan 2.2 baseline worker; no public production or LoRA quality claim."""
import hashlib
import hmac
import json
import os
import sqlite3
import threading
import uuid
from pathlib import Path

class PrivateVideo:
    def __init__(self, root, generate):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "jobs.sqlite"
        self.generate = generate
        self.lock = threading.Lock()
        with sqlite3.connect(self.db) as db:
            db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, request_key TEXT UNIQUE, payload TEXT NOT NULL, status TEXT NOT NULL, sha256 TEXT, bytes INTEGER)")
    def submit(self, request_key, prompt):
        payload = json.dumps({"prompt": prompt}, ensure_ascii=False)
        jid = uuid.uuid4().hex
        with sqlite3.connect(self.db) as db:
            db.execute("INSERT OR IGNORE INTO jobs(id,request_key,payload,status) VALUES(?,?,?,'queued')",(jid,request_key,payload))
            row=db.execute("SELECT id,payload FROM jobs WHERE request_key=?",(request_key,)).fetchone()
        if row[1]!=payload:
            raise ValueError("request key conflict")
        return row[0],row[0]==jid
    def status(self, jid):
        with sqlite3.connect(self.db) as db:
            row=db.execute("SELECT id,status,sha256,bytes FROM jobs WHERE id=?",(jid,)).fetchone()
        if row is None:
            return None
        result={"job_id":row[0],"status":row[1]}
        if row[1]=="done":
            result.update(sha256=row[2],bytes=row[3])
        return result
    def run(self, jid):
        # Single local GPU worker. Restarted running work is NOT blindly resubmitted.
        with self.lock:
            with sqlite3.connect(self.db) as db:
                if db.execute("UPDATE jobs SET status='running' WHERE id=? AND status='queued'",(jid,)).rowcount!=1:
                    return
                payload=db.execute("SELECT payload FROM jobs WHERE id=?",(jid,)).fetchone()[0]
            path=self.root/(jid+".mp4")
            try:
                self.generate(json.loads(payload)["prompt"],path)
                size=path.stat().st_size
                if size<=0:
                    raise ValueError("empty artifact")
                digest=hashlib.sha256()
                with path.open("rb") as f:
                    for data in iter(lambda:f.read(1024*1024),b""):
                        digest.update(data)
                with sqlite3.connect(self.db) as db:
                    db.execute("UPDATE jobs SET status='done',sha256=?,bytes=? WHERE id=?",(digest.hexdigest(),size,jid))
            except Exception:
                path.unlink(missing_ok=True)
                with sqlite3.connect(self.db) as db:
                    db.execute("UPDATE jobs SET status='failed' WHERE id=?",(jid,))

def local_generator(weights):
    weights=Path(weights).resolve()
    if not weights.is_dir() or not (weights/"model_index.json").is_file():
        raise ValueError("explicit local Diffusers weights required")
    def generate(prompt,path):
        # Do not fetch new weights on a request.
        os.environ["HF_HUB_OFFLINE"]="1"
        os.environ["TRANSFORMERS_OFFLINE"]="1"
        import tempfile
        from theama.inference.t2v import load_pipeline,generate_frames,save_frames
        from theama.inference.mux import mux_mp4,probe_mp4
        pipe,spec=load_pipeline("ti2v-5b",model_path=weights)
        frames=generate_frames(pipe,spec,prompt,seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            save_frames(frames,tmp)
            mux_mp4(tmp,str(path),fps=spec.fps)
        info=probe_mp4(str(path))
        if not (4.5<=info["duration"]<=5.5) or not info["width"] or not info["height"]:
            raise ValueError("invalid baseline artifact")
    return generate

def build_router(env=os.environ):
    from fastapi import APIRouter,BackgroundTasks,Header,HTTPException
    from fastapi.responses import FileResponse
    from pydantic import BaseModel,Field,ConfigDict
    router=APIRouter(prefix="/api/bitstar/video")
    if env.get("THEAMA_SANDBOX_VIDEO_ENABLED")!="true" or env.get("THEAMA_ENVIRONMENT")!="sandbox":
        return router
    key=env.get("THEAMA_GATEWAY_KEY","")
    if len(key)<32 or not env.get("THEAMA_LOCAL_WEIGHTS") or not env.get("THEAMA_PRIVATE_OUTPUT_DIR"):
        raise ValueError("private local video configuration required")
    service=PrivateVideo(env["THEAMA_PRIVATE_OUTPUT_DIR"],local_generator(env["THEAMA_LOCAL_WEIGHTS"]))
    class VideoRequest(BaseModel):
        model_config=ConfigDict(extra="forbid")
        request_key: str=Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")
        prompt: str=Field(min_length=1,max_length=8000)
        seconds: int
        resolution: str
        audio: bool
    def auth(authorization):
        if not hmac.compare_digest(authorization or "", "Bearer "+key):
            raise HTTPException(401,"unauthorized")
    @router.post("")
    def submit(req:VideoRequest,background:BackgroundTasks,authorization:str=Header(default="")):
        auth(authorization)
        if req.seconds!=5 or req.resolution!="720p" or req.audio is not False:
            raise HTTPException(400,"unsupported")
        try:
            jid,created=service.submit(req.request_key,req.prompt)
        except ValueError:
            raise HTTPException(409,"request key conflict")
        if created:
            background.add_task(service.run,jid)
        return service.status(jid)
    @router.get("/{jid}")
    def status(jid:str,authorization:str=Header(default="")):
        auth(authorization)
        row=service.status(jid)
        if row is None:
            raise HTTPException(404,"job not found")
        return row
    @router.get("/{jid}/artifact")
    def artifact(jid:str,authorization:str=Header(default="")):
        auth(authorization)
        row=service.status(jid)
        if not row or row["status"]!="done":
            raise HTTPException(404,"artifact unavailable")
        return FileResponse(service.root/(jid+".mp4"),media_type="video/mp4")
    return router
