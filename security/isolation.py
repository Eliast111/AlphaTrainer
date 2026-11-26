"""Propriedade persistente de modelos."""
import json, os, tempfile, threading
from pathlib import Path
from security.permissions import PermissionError
from security.file_lock import process_file_lock
class ModelIsolation:
    def __init__(self,path):
        self.path=Path(path); self._lock=threading.RLock(); self._owners=self._load()
    def _load(self):
        if not self.path.exists(): return {}
        try:
            d=json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(d,dict) or d.get("format")!="alpha_model_owners_v1" or not isinstance(d.get("owners"),dict): raise ValueError
            if any(not isinstance(k,str) or not k or not isinstance(v,str) or not v for k,v in d["owners"].items()): raise ValueError
            return d["owners"]
        except (OSError,ValueError,TypeError) as e: raise ValueError("Registo de proprietarios invalido.") from e
    def _save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True); fd,tmp=tempfile.mkstemp(prefix=".owners-",dir=str(self.path.parent))
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as f: json.dump({"format":"alpha_model_owners_v1","owners":self._owners},f,sort_keys=True); f.flush(); os.fsync(f.fileno())
            os.chmod(tmp,0o600); os.replace(tmp,self.path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    def register(self,model_id,owner_id):
        if not isinstance(model_id,str) or not model_id or not isinstance(owner_id,str) or not owner_id: raise ValueError("Identidade invalida.")
        with self._lock, process_file_lock(self.path):
            self._owners = self._load()
            if model_id in self._owners: raise ValueError("Modelo ja possui proprietario.")
            self._owners[model_id]=owner_id; self._save()
    def owner_of(self,model_id):
        with self._lock, process_file_lock(self.path):
            self._owners = self._load()
            return self._owners.get(model_id)
    def require_access(self,model_id,owner_id):
        with self._lock, process_file_lock(self.path):
            self._owners = self._load()
            if self._owners.get(model_id)!=owner_id: raise PermissionError("Acesso ao modelo negado.")
    def remove(self,model_id,owner_id):
        with self._lock, process_file_lock(self.path):
            self._owners = self._load()
            if self._owners.get(model_id) != owner_id:
                raise PermissionError("Acesso ao modelo negado.")
            del self._owners[model_id]; self._save()
    def reconcile(self, existing_model_ids):
        """Remove apenas referencias de propriedade para modelos inexistentes.

        Nunca atribui modelos sem proprietario a um utilizador. Isto evita
        transferencias de propriedade implicitas durante a recuperacao.
        """
        if isinstance(existing_model_ids, (str, bytes)):
            raise TypeError("A lista de modelos existentes e invalida.")
        existing = set(existing_model_ids)
        if any(not isinstance(name, str) or not name for name in existing):
            raise ValueError("A lista de modelos existentes e invalida.")
        with self._lock, process_file_lock(self.path):
            self._owners = self._load()
            stale = [name for name in self._owners if name not in existing]
            if stale:
                for name in stale:
                    del self._owners[name]
                self._save()
            return tuple(sorted(stale))

    def list_owned(self,owner_id):
        with self._lock, process_file_lock(self.path):
            self._owners = self._load()
            return sorted(k for k,v in self._owners.items() if v==owner_id)
