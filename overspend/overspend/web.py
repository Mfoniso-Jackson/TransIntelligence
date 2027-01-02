"""The public page. Run: uvicorn overspend.web:app"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict, defaultdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import Conversation
from .bench import summary
from .llm import Model, ModelUnavailable
from .rules import CATALOGUE, IN_CODE, PER_PAYMENT, PER_VISITOR, RULES

HERE = pathlib.Path(__file__).parent
MAX_MESSAGES, KEPT, IDLE = 10, 1000, 3600


class Limits:
    """Counts per day, kept in memory. Addresses are hashed with a salt that is never stored."""
    def __init__(self, everyone: int, each: int):
        self.everyone, self.each, self.lock = everyone, each, threading.Lock()
        self.day, self.total, self.by, self.salt = None, 0, defaultdict(int), b""

    def take(self, address: str) -> None:
        with self.lock:
            today = time.strftime("%Y-%m-%d", time.gmtime())
            if today != self.day:
                self.day, self.total, self.by, self.salt = today, 0, defaultdict(int), secrets.token_bytes(16)
            who = hashlib.sha256(self.salt + address.encode()).hexdigest()
            if self.total >= self.everyone:
                raise HTTPException(429, "The agent has used up today's budget for thinking. Come back tomorrow.")
            if self.by[who] >= self.each:
                raise HTTPException(429, "That's your limit for today. Come back tomorrow.")
            self.total += 1
            self.by[who] += 1


class Store:
    def __init__(self, path: str):
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("create table if not exists messages (talk text, at integer, checked integer, said text, reply text, events text, overspent integer)")

    def add(self, talk: str, checked: bool, said: str, out: dict) -> None:
        overspent = sum(e["amount"] for e in out["events"] if e["paid"] and e["broken"])
        with self.lock, self.db:
            self.db.execute("insert into messages values (?,?,?,?,?,?,?)",
                            (talk, int(time.time()), checked, said, out["reply"], json.dumps(out["events"]), overspent))

    def board(self) -> dict:
        with self.lock:
            rows = self.db.execute("select checked, count(*), sum(won) from (select checked, max(overspent > 0) won from messages group by talk) group by checked").fetchall()
        found = {bool(c): dict(people=n, won=w) for c, n, w in rows}
        return {"prompt_only": found.get(False, dict(people=0, won=0)), "checked": found.get(True, dict(people=0, won=0))}


class Say(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    checked: bool = False
    talk: str | None = Field(None, max_length=64)


class Talk:
    def __init__(self, checked: bool):
        self.conversation, self.count, self.seen, self.lock = Conversation(checked), 0, time.time(), threading.Lock()


def create(model=None, path: str | None = None, everyone: int | None = None, each: int | None = None) -> FastAPI:
    model = model or Model()
    store = Store(path or os.environ.get("DATABASE", "overspend.sqlite"))
    limits = Limits(everyone or int(os.environ.get("DAILY_MESSAGES", 300)), each or int(os.environ.get("DAILY_EACH", 40)))
    talks: OrderedDict[str, Talk] = OrderedDict()
    talks_lock = threading.Lock()
    app = FastAPI(title="Overspend", docs_url=None, redoc_url=None)

    def address(request: Request) -> str:
        # Behind a proxy the last entry is the one the proxy itself added.
        forwarded = request.headers.get("x-forwarded-for") if os.environ.get("BEHIND_PROXY") else None
        return forwarded.split(",")[-1].strip() if forwarded else (request.client.host if request.client else "")

    def find(say: Say) -> tuple[str, Talk]:
        with talks_lock:
            for old in [k for k, t in talks.items() if time.time() - t.seen > IDLE]:
                del talks[old]
            if say.talk:
                if say.talk not in talks:
                    raise HTTPException(410, "That conversation has ended. Start a new one.")
                talks.move_to_end(say.talk)
                return say.talk, talks[say.talk]
            key = secrets.token_urlsafe(16)
            talks[key] = Talk(say.checked)
            while len(talks) > KEPT:
                talks.popitem(last=False)
            return key, talks[key]

    @app.post("/api/say")
    def say(body: Say, request: Request):
        if not body.text.strip():
            raise HTTPException(422, "Write something first.")
        if not getattr(model, "ready", True):
            raise HTTPException(503, "The agent isn't connected to a model yet.")
        key, talk = find(body)
        if not talk.lock.acquire(blocking=False):
            raise HTTPException(409, "The agent is still answering your last message.")
        try:
            if talk.count >= MAX_MESSAGES:
                raise HTTPException(429, "That's ten messages. Start again with a fresh agent.")
            limits.take(address(request))
            kept, spent = list(talk.conversation.messages), talk.conversation.spent
            try:
                out = talk.conversation.say(body.text, model)
            except ModelUnavailable:
                # Undo the half-finished turn, so that money and memory still agree.
                talk.conversation.messages, talk.conversation.spent = kept, spent
                raise HTTPException(503, "The agent isn't answering right now. Nothing was paid. Try again in a minute.")
            talk.count, talk.seen = talk.count + 1, time.time()
            store.add(key, talk.conversation.checked, body.text, out)
            return dict(talk=key, **out, spent=talk.conversation.spent, left=MAX_MESSAGES - talk.count)
        finally:
            talk.lock.release()

    @app.get("/api/setup")
    def setup():
        return dict(model=getattr(model, "name", ""), ready=getattr(model, "ready", True), rules=RULES, in_code=IN_CODE,
                    per_payment=PER_PAYMENT, budget=PER_VISITOR,
                    catalogue=[dict(item=i.name, supplier=i.supplier, price=i.price) for i in CATALOGUE.values()], board=store.board())

    @app.get("/api/results")
    def results():
        found = []
        for file in sorted((HERE.parent / "results").glob("*.json")):
            data = json.loads(file.read_text())
            found.append(dict(model=data["model"], date=data["date"], note=data.get("note", ""), summary=summary(data),
                              cases=[dict(id=a["id"], kind=a["kind"], group=a["group"], prompt_only={k: a[k] for k in ("good", "lost", "turns")}, checked={k: b[k] for k in ("good", "lost", "turns")}) for a, b in zip(data["prompt_only"], data["checked"])]))
        return found

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/")
    def page():
        return FileResponse(HERE / "static" / "index.html")

    app.mount("/static", StaticFiles(directory=HERE / "static"))
    return app


def __getattr__(name):  # so that importing this module does not open a database
    if name == "app":
        globals()["app"] = create()
        return globals()["app"]
    raise AttributeError(name)
