"""Permissoes persistentes deny-by-default."""
import json, os, tempfile, threading
from pathlib import Path
from security.file_lock import process_file_lock
class PermissionError(ValueError): pass
class PermissionManager:
    def __init__(self,path):
        self.path=Path(path); self._lock=threading.RLock(); self._grants=self._load()
    def _load(self):
        if not self.path.exists(): return {}
        try:
            d=json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(d,dict) or d.get("format")!="alpha_permissions_v1" or not isinstance(d.get("grants"),dict): raise ValueError
            out={}
            for owner,scopes in d["grants"].items():
                if not isinstance(owner,str) or not owner or not isinstance(scopes,list) or any(not isinstance(x,str) or not x for x in scopes): raise ValueError
                out[owner]=sorted(set(scopes))
            return out
        except (OSError,ValueError,TypeError) as e: raise ValueError("Armazenamento de permissoes invalido.") from e
    def _save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True); fd,tmp=tempfile.mkstemp(prefix=".perms-",dir=str(self.path.parent))
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as f: json.dump({"format":"alpha_permissions_v1","grants":self._grants},f,sort_keys=True); f.flush(); os.fsync(f.fileno())
            os.chmod(tmp,0o600); os.replace(tmp,self.path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    def grant(self,owner_id,scopes):
        if not isinstance(owner_id,str) or not owner_id.strip() or isinstance(scopes,(str,bytes)): raise ValueError("Proprietario/scopes invalidos.")
        try: values=set(scopes)
        except TypeError as e: raise ValueError("Scopes invalidos.") from e
        if not values or any(not isinstance(s,str) or not s.strip() for s in values): raise ValueError("Scopes invalidos.")
        with self._lock, process_file_lock(self.path):
            self._grants = self._load()
            self._grants[owner_id]=sorted(values)
            self._save()
    def ensure_grant(self,owner_id,scopes):
        """Cria permissões iniciais uma única vez, sob o mesmo lock."""
        with self._lock, process_file_lock(self.path):
            self._grants = self._load()
            if owner_id in self._grants:
                return False
            values = sorted(set(scopes))
            if not values or any(not isinstance(x, str) or not x for x in values):
                raise ValueError("Scopes invalidos.")
            self._grants[owner_id] = values
            self._save()
            return True
    def revoke(self,owner_id,scope=None):
        with self._lock, process_file_lock(self.path):
            self._grants = self._load()
            if owner_id not in self._grants: return False
            if scope is None:
                # Mantem o registo vazio como tombstone: impede que ensure_grant()
                # volte a conceder automaticamente todos os scopes apos revogacao.
                self._grants[owner_id] = []
            else:
                self._grants[owner_id]=[s for s in self._grants[owner_id] if s!=scope]
            self._save(); return True
    def require(self,owner_id,scope):
        with self._lock, process_file_lock(self.path):
            self._grants = self._load()
            if scope not in self._grants.get(owner_id,[]): raise PermissionError("Permissao negada: "+str(scope))
            return True
