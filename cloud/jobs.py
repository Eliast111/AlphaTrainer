"""Fila persistente de tarefas cloud do AlphaTrainer.

A fila usa SQLite local (um worker por processo) e guarda apenas JSON validado.
Tokens, objetos Python e caminhos locais nunca entram no payload das tarefas.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
import inspect
from pathlib import Path
from contextlib import contextmanager


TERMINAL = {"completed", "failed", "cancelled"}


class CloudJobError(RuntimeError):
    pass


class CloudJobManager:
    def __init__(self, database, runner, *, poll_interval=0.2, max_jobs=1000,
                 max_jobs_per_user=20, autostart=True):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.runner = runner
        self.poll_interval = float(poll_interval)
        self.max_jobs = int(max_jobs)
        self.max_jobs_per_user = int(max_jobs_per_user)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._init_db()
        self._runner_accepts_progress = len(inspect.signature(runner).parameters) >= 2
        try:
            os.chmod(self.database, 0o600)
        except OSError:
            pass
        # A Fase 10 suporta um único processo WSGI por diretório de dados.
        # Assim, qualquer tarefa ainda em execução pertence ao processo anterior
        # e não pode ser retomada com segurança (os pesos estavam em memória).
        now = time.time()
        with self._db() as db:
            db.execute("UPDATE cloud_jobs SET status='failed', error='Worker interrompido; tarefa encerrada sem retoma automática.', updated_at=?, finished_at=? WHERE status='running'",
                       (now, now))
        if autostart:
            self.start()

    def _connect(self):
        db = sqlite3.connect(str(self.database), timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @contextmanager
    def _db(self):
        db = self._connect()
        try:
            with db:
                yield db
        finally:
            db.close()

    def _init_db(self):
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS cloud_jobs (
                id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, model_name TEXT NOT NULL,
                kind TEXT NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL,
                result TEXT, error TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL,
                started_at REAL, finished_at REAL, progress REAL NOT NULL DEFAULT 0,
                current_step INTEGER NOT NULL DEFAULT 0, total_steps INTEGER NOT NULL DEFAULT 0,
                heartbeat_at REAL, cancel_requested INTEGER NOT NULL DEFAULT 0
            )""")
            columns = {row[1] for row in db.execute("PRAGMA table_info(cloud_jobs)")}
            migrations = {
                "progress": "ALTER TABLE cloud_jobs ADD COLUMN progress REAL NOT NULL DEFAULT 0",
                "current_step": "ALTER TABLE cloud_jobs ADD COLUMN current_step INTEGER NOT NULL DEFAULT 0",
                "total_steps": "ALTER TABLE cloud_jobs ADD COLUMN total_steps INTEGER NOT NULL DEFAULT 0",
                "heartbeat_at": "ALTER TABLE cloud_jobs ADD COLUMN heartbeat_at REAL",
                "cancel_requested": "ALTER TABLE cloud_jobs ADD COLUMN cancel_requested INTEGER NOT NULL DEFAULT 0",
            }
            for name, sql in migrations.items():
                if name not in columns:
                    db.execute(sql)
            db.execute("CREATE INDEX IF NOT EXISTS idx_cloud_jobs_owner ON cloud_jobs(owner_id, created_at DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_cloud_jobs_queue ON cloud_jobs(status, created_at)")

    @staticmethod
    def _decode(row):
        if row is None:
            return None
        item = dict(row)
        item["payload"] = json.loads(item["payload"])
        item["result"] = json.loads(item["result"]) if item["result"] else None
        return item

    def submit(self, owner_id, model_name, payload, kind="train"):
        if not isinstance(owner_id, str) or not owner_id or not isinstance(model_name, str) or not model_name:
            raise ValueError("Identidade ou modelo inválido.")
        if kind != "train" or not isinstance(payload, dict):
            raise ValueError("Tipo de tarefa inválido.")
        encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
        now = time.time()
        job_id = uuid.uuid4().hex
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM cloud_jobs WHERE status IN ('completed','failed','cancelled') AND finished_at < ?",
                       (now - 30 * 86400,))
            total = db.execute("SELECT COUNT(*) FROM cloud_jobs WHERE status IN ('queued','running')").fetchone()[0]
            owned = db.execute("SELECT COUNT(*) FROM cloud_jobs WHERE owner_id=? AND status IN ('queued','running')", (owner_id,)).fetchone()[0]
            if total >= self.max_jobs or owned >= self.max_jobs_per_user:
                db.rollback()
                raise CloudJobError("Limite de tarefas ativas atingido.")
            db.execute("INSERT INTO cloud_jobs(id,owner_id,model_name,kind,payload,status,created_at,updated_at) VALUES(?,?,?,?,?,'queued',?,?)",
                       (job_id, owner_id, model_name, kind, encoded, now, now))
            db.commit()
        self._wake.set()
        return self.get(owner_id, job_id)

    def get(self, owner_id, job_id):
        with self._db() as db:
            row = db.execute("SELECT * FROM cloud_jobs WHERE id=? AND owner_id=?", (job_id, owner_id)).fetchone()
        return self._decode(row)

    def list(self, owner_id, limit=50):
        limit = max(1, min(int(limit), 100))
        with self._db() as db:
            rows = db.execute("SELECT * FROM cloud_jobs WHERE owner_id=? ORDER BY created_at DESC LIMIT ?", (owner_id, limit)).fetchall()
        return [self._decode(row) for row in rows]

    def update_progress(self, job_id, current_step, total_steps, metrics=None):
        current_step = max(0, int(current_step))
        total_steps = max(1, int(total_steps))
        now = time.time()
        progress = min(100.0, current_step * 100.0 / total_steps)
        with self._db() as db:
            row = db.execute("SELECT cancel_requested FROM cloud_jobs WHERE id=? AND status='running'", (job_id,)).fetchone()
            if row is None:
                return True
            db.execute("UPDATE cloud_jobs SET current_step=?, total_steps=?, progress=?, heartbeat_at=?, updated_at=? WHERE id=? AND status='running'",
                       (current_step, total_steps, progress, now, now, job_id))
            return bool(row["cancel_requested"])

    def cancel(self, owner_id, job_id):
        now = time.time()
        with self._db() as db:
            cur = db.execute("UPDATE cloud_jobs SET status='cancelled', updated_at=?, finished_at=? WHERE id=? AND owner_id=? AND status='queued'",
                             (now, now, job_id, owner_id))
            if cur.rowcount:
                return "cancelled"
            cur = db.execute("UPDATE cloud_jobs SET cancel_requested=1, updated_at=? WHERE id=? AND owner_id=? AND status='running'",
                             (now, job_id, owner_id))
            if cur.rowcount:
                return "requested"
            row = db.execute("SELECT status FROM cloud_jobs WHERE id=? AND owner_id=?", (job_id, owner_id)).fetchone()
        if row is None:
            return None
        return False

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._work, name="alpha-cloud-jobs", daemon=True)
            self._thread.start()

    def close(self, timeout=2):
        # Impede novas reservas e pede ao treino atual para parar no próximo
        # callback de época. O runner termina a tarefa como cancelled.
        self._stop.set()
        self._wake.set()
        now = time.time()
        with self._db() as db:
            db.execute("UPDATE cloud_jobs SET cancel_requested=1, updated_at=? WHERE status='running'",
                       (now,))
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=max(0.0, float(timeout)))
        return not bool(thread and thread.is_alive())

    def _claim(self):
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id FROM cloud_jobs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
            if row is None:
                db.commit()
                return None
            now = time.time()
            cur = db.execute("UPDATE cloud_jobs SET status='running', started_at=?, heartbeat_at=?, updated_at=?, current_step=0, progress=0 WHERE id=? AND status='queued'", (now, now, now, row["id"]))
            db.commit()
            return row["id"] if cur.rowcount else None

    def _finish(self, job_id, status, result=None, error=None):
        now = time.time()
        encoded = json.dumps(result, allow_nan=False, separators=(",", ":")) if result is not None else None
        with self._db() as db:
            db.execute("UPDATE cloud_jobs SET status=?, result=?, error=?, updated_at=?, finished_at=?, progress=CASE WHEN ?='completed' THEN 100.0 ELSE progress END WHERE id=? AND status='running'",
                       (status, encoded, error, now, now, status, job_id))

    def _work(self):
        while not self._stop.is_set():
            job_id = self._claim()
            if job_id is None:
                self._wake.wait(self.poll_interval)
                self._wake.clear()
                continue
            job = None
            with self._db() as db:
                job = self._decode(db.execute("SELECT * FROM cloud_jobs WHERE id=?", (job_id,)).fetchone())
            try:
                report = lambda step, total, metrics=None: self.update_progress(job_id, step, total, metrics)
                result = self.runner(job, report) if self._runner_accepts_progress else self.runner(job)
                # Força JSON finito antes de marcar como concluído.
                json.dumps(result, allow_nan=False)
                if isinstance(result, dict) and result.pop("_alpha_cancelled", False):
                    self._finish(job_id, "cancelled", result=result)
                else:
                    self._finish(job_id, "completed", result=result)
            except Exception:
                # Não guardar detalhes internos, caminhos ou segredos.
                self._finish(job_id, "failed", error="O treino falhou. Consulta os registos do servidor.")
