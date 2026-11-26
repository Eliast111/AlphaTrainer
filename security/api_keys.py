"""API keys com hash HMAC, expiração e revogação."""
import hashlib, hmac, json, os, secrets, tempfile, threading, time, uuid
from pathlib import Path
from security.file_lock import process_file_lock

class APIKeyError(ValueError): pass

class APIKeyManager:
    def __init__(self, path, pepper=None):
        self.path=Path(path); self.pepper=pepper or os.environ.get("ALPHATRAINER_API_KEY_PEPPER")
        if not isinstance(self.pepper,str) or len(self.pepper)<32: raise APIKeyError("Configure ALPHATRAINER_API_KEY_PEPPER com pelo menos 32 caracteres.")
        self._lock=threading.RLock(); self._records=self._load()
    def _digest(self,key): return hmac.new(self.pepper.encode(),key.encode(),hashlib.sha256).hexdigest()
    def _load(self):
        if not self.path.exists(): return {}
        try:
            data=json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data,dict) or data.get("format")!="alpha_api_keys_v1" or not isinstance(data.get("keys"),dict): raise ValueError
            for k,v in data["keys"].items():
                if not isinstance(k,str) or not isinstance(v,dict) or not isinstance(v.get("digest"),str) or len(v["digest"])!=64 or not isinstance(v.get("owner_id"),str) or not v["owner_id"] or not isinstance(v.get("scopes"),list) or not all(isinstance(s,str) and s for s in v["scopes"]) or not isinstance(v.get("revoked"),bool): raise ValueError
                expiry=v.get("expires_at")
                if expiry is not None and (not isinstance(expiry,(int,float)) or isinstance(expiry,bool)): raise ValueError
            return data["keys"]
        except (OSError,ValueError,TypeError) as e: raise APIKeyError("Armazenamento de API Keys invalido.") from e
    def _save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True); fd,tmp=tempfile.mkstemp(prefix=".keys-",dir=str(self.path.parent))
        try:
            with os.fdopen(fd,"w",encoding="utf-8") as f: json.dump({"format":"alpha_api_keys_v1","keys":self._records},f,sort_keys=True); f.flush(); os.fsync(f.fileno())
            os.chmod(tmp,0o600); os.replace(tmp,self.path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    def create(self,owner_id,scopes,expires_at=None):
        if not isinstance(owner_id,str) or not owner_id.strip(): raise APIKeyError("owner_id invalido.")
        if isinstance(scopes,(str,bytes)): raise APIKeyError("Scopes devem ser uma colecao.")
        try: scopes=sorted(set(scopes))
        except TypeError as e: raise APIKeyError("Scopes invalidos.") from e
        if not scopes or any(not isinstance(s,str) or not s.strip() for s in scopes): raise APIKeyError("Scopes invalidos.")
        if expires_at is not None and (not isinstance(expires_at,(int,float)) or isinstance(expires_at,bool) or expires_at<=time.time()): raise APIKeyError("Expiracao invalida.")
        secret="alpha_"+secrets.token_urlsafe(32); kid=uuid.uuid4().hex
        with self._lock, process_file_lock(self.path):
            self._records = self._load()
            self._records[kid]={"digest":self._digest(secret),"owner_id":owner_id,"scopes":scopes,"created_at":time.time(),"expires_at":expires_at,"revoked":False}; self._save()
        return {"key_id":kid,"api_key":secret,"owner_id":owner_id,"scopes":scopes,"expires_at":expires_at}
    def validate(self,key,required_scope=None):
        if not isinstance(key,str) or not key.startswith("alpha_"): raise APIKeyError("API Key invalida.")
        digest=self._digest(key)
        with self._lock, process_file_lock(self.path):
            self._records = self._load()
            for kid,item in self._records.items():
                if hmac.compare_digest(item["digest"],digest):
                    if item["revoked"] or (item["expires_at"] is not None and item["expires_at"]<=time.time()): raise APIKeyError("API Key expirada ou revogada.")
                    if required_scope and required_scope not in item["scopes"]: raise APIKeyError("Scope insuficiente.")
                    return {"key_id":kid,"owner_id":item["owner_id"],"scopes":list(item["scopes"])}
        raise APIKeyError("API Key invalida.")
    def revoke(self,key_id,owner_id=None):
        with self._lock, process_file_lock(self.path):
            self._records = self._load()
            item=self._records.get(key_id)
            if item is None or (owner_id is not None and item["owner_id"]!=owner_id): raise APIKeyError("API Key nao encontrada.")
            item["revoked"]=True; self._save(); return True
