"""Auditoria encadeada SHA-256; nao e armazenamento WORM."""
import hashlib,json,os,threading,time
from pathlib import Path
from security.file_lock import process_file_lock
class AuditLogError(RuntimeError): pass
class AuditLog:
    def __init__(self,path):
        self.path=Path(path); self._lock=threading.RLock(); self._events=[]; self.path.parent.mkdir(parents=True,exist_ok=True)
        with process_file_lock(self.path):
            self._load()
    @staticmethod
    def _hash(obj):
        return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    def _load(self):
        if not self.path.exists(): return
        previous="0"*64
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                rec=json.loads(line); event=rec["event"]
                if not isinstance(event,dict) or rec.get("previous_hash")!=previous or rec.get("hash")!=self._hash({"event":event,"previous_hash":previous}): raise AuditLogError("Cadeia de auditoria invalida.")
                previous=rec["hash"]; self._events.append(rec)
        except AuditLogError: raise
        except Exception as e: raise AuditLogError("Ficheiro de auditoria invalido.") from e
    def record(self,actor,action,resource="",status="success",details=None):
        event={"timestamp":time.time(),"actor":str(actor),"action":str(action),"resource":str(resource),"status":str(status),"details":details or {}}
        with self._lock, process_file_lock(self.path):
            self._events = []
            self._load()
            prev=self._events[-1]["hash"] if self._events else "0"*64
            rec={"event":event,"previous_hash":prev}; rec["hash"]=self._hash(rec)
            line=json.dumps(rec,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False) + "\n"
            fd=os.open(str(self.path),os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
            with os.fdopen(fd,"a",encoding="utf-8") as f: f.write(line); f.flush(); os.fsync(f.fileno())
            self._events.append(rec); return dict(event)
    def verify(self):
        with self._lock, process_file_lock(self.path):
            self._events = []
            self._load()
            prev="0"*64
            for rec in self._events:
                if rec["previous_hash"]!=prev or rec["hash"]!=self._hash({"event":rec["event"],"previous_hash":prev}): return False
                prev=rec["hash"]
            return True
    def events(self):
        with self._lock, process_file_lock(self.path):
            self._events = []
            self._load()
            return [dict(x["event"]) for x in self._events]
