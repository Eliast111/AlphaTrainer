"""Autorizacao centralizada e fachada segura para AlphaCore."""
from security.api_keys import APIKeyError
class SecurityGateway:
    def __init__(self,api_keys,permissions,rate_limiter,audit_log,isolation):
        self.api_keys=api_keys; self.permissions=permissions; self.rate_limiter=rate_limiter; self.audit_log=audit_log; self.isolation=isolation
    def authorize(self,api_key,scope,model_id=None):
        actor="unknown"
        try:
            ident=self.api_keys.validate(api_key,scope); actor=ident["owner_id"]
            self.permissions.require(actor,scope); self.rate_limiter.check(actor)
            if model_id is not None: self.isolation.require_access(model_id,actor)
            self.audit_log.record(actor,"authorize:"+scope,model_id or "","success")
            return ident
        except Exception as exc:
            try: self.audit_log.record(actor,"authorize:"+str(scope),model_id or "","denied",{"reason":type(exc).__name__})
            except Exception: pass
            raise
    def authorize_model(self,key,model_id,scope): return self.authorize(key,scope,model_id)
