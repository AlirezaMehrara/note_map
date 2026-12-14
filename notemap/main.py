import subprocess
import sys
from pathlib import Path
from typing import Literal

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import analyze, chat, db, docs, extract

app = FastAPI(title="NoteMap")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])


@app.middleware("http")
async def json_writes_only(request: Request, call_next):
    # Other websites cannot send JSON here without a CORS preflight, which fails.
    if request.method in ("POST", "PUT") and request.headers.get("content-type") != "application/json":
        return JSONResponse({"detail": "JSON required"}, status_code=415)
    return await call_next(request)


class PathBody(BaseModel):
    path: str


class Settings(BaseModel):
    model: str = Field(min_length=1)
    categories: list[str]
    clusters: int = Field(ge=0, le=30)
    min_confidence: float = Field(ge=0, le=1)
    base_url: str = Field(pattern=r"^https?://")
    api_key: str = ""  # empty keeps the saved key for the same server
    context_chars: int = Field(ge=1000, le=200000)
    ignore: list[str]


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatBody(BaseModel):
    message: str = Field(min_length=1)
    model: str = Field(min_length=1)
    history: list[Message] = []
    paths: list[str] = []  # empty means every indexed file
    allow_remote: bool = False


def folders():
    with db.connect() as con:
        return [r["path"] for r in con.execute("SELECT path FROM folders ORDER BY path")]


# files embedded with the current model
def indexed():
    model = db.get_settings()["model"]
    with db.connect() as con:
        rows = con.execute("SELECT path, text, vector FROM files WHERE model = ? ORDER BY path", (model,))
        return [dict(r) for r in rows]


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


@app.get("/api/folders")
def get_folders():
    return folders()


@app.post("/api/folders")
def add_folder(body: PathBody):
    path = Path(body.path).expanduser()
    if not body.path.strip() or not path.is_dir():
        raise HTTPException(400, "Folder not found")
    with db.connect() as con:
        con.execute("INSERT OR IGNORE INTO folders VALUES (?)", (str(path.resolve()),))
    return folders()


@app.delete("/api/folders")
def remove_folder(path: str):
    with db.connect() as con:
        con.execute("DELETE FROM folders WHERE path = ?", (path,))
    list_files()  # drops index entries that are no longer covered
    return folders()


@app.post("/api/pick")
def pick_folder():
    """Open the system folder dialog (in a subprocess, since Tk needs its own main thread)."""
    code = ("import sys,tkinter as tk,tkinter.filedialog as fd;sys.stdout.reconfigure(encoding='utf-8');"
            "r=tk.Tk();r.withdraw();r.attributes('-topmost',1);print(fd.askdirectory())")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8")
    if done.returncode:
        raise HTTPException(400, "No folder dialog here; type the path instead")
    return {"path": done.stdout.strip()}


@app.get("/api/files")
def list_files():
    settings = db.get_settings()
    found = docs.scan(folders(), settings["ignore"])

    with db.connect() as con:
        known = {}
        for r in con.execute("SELECT path, stamp, model FROM files"):
            known[r["path"]] = r

        # forget files that are gone or ignored now
        for path in known:
            if path not in found:
                con.execute("DELETE FROM files WHERE path = ?", (path,))

    result = []
    for path, stamp in found.items():
        row = known.get(path)
        if not row:
            status = "new"
        elif row["stamp"] == stamp and row["model"] == settings["model"]:
            status = "indexed"
        else:
            status = "changed"
        result.append({"path": path, "status": status})
    return result


@app.post("/api/index")
def index_file(body: PathBody):
    stamp = docs.scan(folders(), db.get_settings()["ignore"]).get(body.path)
    if stamp is None:  # only files inside chosen folders
        raise HTTPException(404, "File is not in a chosen folder")
    model = db.get_settings()["model"]
    try:
        text = extract.extract(body.path)
    except Exception as e:
        raise HTTPException(422, f"Could not read file: {e}")
    chunks = docs.chunk(text)
    if not chunks:
        raise HTTPException(422, "No text found (scanned PDFs need OCR)")
    name = Path(body.path).name
    vectors = docs.encode([f"{name}\n{c}" for c in chunks], model)
    file_vector = docs.unit(vectors.mean(axis=0))  # one vector for the whole file

    with db.connect() as con:
        con.execute("DELETE FROM files WHERE path = ?", (body.path,))
        cur = con.execute("INSERT INTO files (path, stamp, model, text, vector) VALUES (?, ?, ?, ?, ?)",
                          (body.path, stamp, model, text, file_vector.tobytes()))
        file_id = cur.lastrowid

        for i, (piece, vector) in enumerate(zip(chunks, vectors)):
            con.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)", (file_id, i, piece, vector.tobytes()))
            con.execute("INSERT INTO search (text, file_id, position) VALUES (?, ?, ?)",
                        (chat.normalize(f"{name} {piece}"), file_id, i))
    return {"chunks": len(chunks)}


@app.post("/api/ignore")
def ignore_file(body: PathBody):
    db.save_settings({"ignore": db.get_settings()["ignore"] + [body.path]})
    list_files()  # drops it from the index
    return {}


@app.delete("/api/index")
def unindex_file(path: str):
    with db.connect() as con:
        con.execute("DELETE FROM files WHERE path = ?", (path,))
    return {}


def matrix(rows):
    return np.stack([np.frombuffer(r["vector"], dtype=np.float32) for r in rows])


@app.get("/api/file")
def file_detail(path: str):
    rows = indexed()
    paths = [r["path"] for r in rows]
    if path not in paths:
        raise HTTPException(404, "Index this file first")
    at = paths.index(path)

    vectors = matrix(rows)
    order = (vectors @ vectors[at]).argsort()[::-1]
    similar = [paths[i] for i in order if i != at]
    return {"text": rows[at]["text"][:5000], "similar": similar[:5]}


@app.get("/api/groups")
def groups(mode: str = "category"):
    rows = indexed()
    if not rows:
        return []
    settings = db.get_settings()
    vectors = matrix(rows)

    picks = []  # (group name, score) for each row
    if mode == "cluster":
        labels = analyze.cluster(vectors, settings["clusters"])
        names = analyze.name_clusters([r["text"] for r in rows], labels)
        for label in labels:
            picks.append((names[label], None))
    else:
        cats = settings["categories"]
        if not cats:
            raise HTTPException(400, "Add categories in Settings")
        cat_vectors = docs.encode(cats, settings["model"], "query")
        for i, score in analyze.classify(vectors, cat_vectors, settings["min_confidence"]):
            picks.append((cats[i] if i >= 0 else "Unsure", score))

    out = {}
    for row, (name, score) in zip(rows, picks):
        if name not in out:
            out[name] = []
        out[name].append({"path": row["path"], "score": score})
    return [{"name": name, "files": files} for name, files in out.items()]


@app.get("/api/settings")
def read_settings():
    s = db.get_settings()
    return s | {"api_key": "", "has_key": bool(s["api_key"]), "local": chat.is_local(s["base_url"])}


@app.put("/api/settings")
def write_settings(body: Settings):
    old, new = db.get_settings(), body.model_dump()
    if not new["api_key"] and new["base_url"] == old["base_url"]:
        new["api_key"] = old["api_key"]  # never send a saved key to a different server
    db.save_settings(new)
    return read_settings()


@app.get("/api/models")
def list_models():
    try:
        models = chat.call("GET", "/models", db.get_settings()).get("data") or []
        return [m["id"] for m in models]
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise HTTPException(502, f"Cannot reach the LLM server: {e}")


@app.post("/api/chat")
def ask(body: ChatBody):
    settings = db.get_settings()
    if not chat.is_local(settings["base_url"]) and not body.allow_remote:
        raise HTTPException(403, "Sending notes to a remote server needs your approval")
    history = [m.model_dump() for m in body.history[-6:]]
    try:
        return chat.answer(body.message, history, set(body.paths), body.model, settings)
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise HTTPException(502, f"LLM request failed: {e}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)