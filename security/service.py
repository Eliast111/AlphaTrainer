"""Fachada autenticada; clientes nunca devem aceder diretamente ao AlphaCore."""
from pathlib import Path
from security.gateway import SecurityGateway

class SecureAlphaService:
    def __init__(self, core, gateway):
        self.core = core
        self.gateway = gateway

    # Operações administrativas: chamar apenas no processo de administração local.
    def create_api_key(self, owner_id, scopes, expires_at=None):
        return self.gateway.api_keys.create(owner_id, scopes, expires_at)

    def grant(self, owner_id, scopes):
        return self.gateway.permissions.grant(owner_id, scopes)

    def revoke_key(self, key_id, owner_id):
        return self.gateway.api_keys.revoke(key_id, owner_id)

    def create_model(self, key, name, layer_sizes, **options):
        ident = self.gateway.authorize(key, "model:create")
        if self.gateway.isolation.owner_of(name) is not None:
            raise ValueError("Nome de modelo ja reservado.")
        model = self.core.create_model(name, layer_sizes, **options)
        try:
            self.gateway.isolation.register(name, ident["owner_id"])
        except Exception:
            self.core.remove_model(name)
            raise
        self.gateway.audit_log.record(ident["owner_id"], "model:create", name)
        return model

    def register_model(self, key, name, model, adapter=None):
        ident = self.gateway.authorize(key, "model:create")
        if self.gateway.isolation.owner_of(name) is not None:
            raise ValueError("Nome de modelo ja reservado.")
        result = self.core.register_model(name, model, adapter=adapter)
        try:
            self.gateway.isolation.register(name, ident["owner_id"])
        except Exception:
            self.core.remove_model(name)
            raise
        self.gateway.audit_log.record(ident["owner_id"], "model:register", name)
        return result

    def _auth(self, key, scope, name):
        return self.gateway.authorize_model(key, name, scope)

    def list_models(self, key):
        ident = self.gateway.authorize(key, "model:list")
        return self.gateway.isolation.list_owned(ident["owner_id"])

    def metadata(self, key, name):
        self._auth(key, "model:read", name)
        return self.core.model_metadata(name)

    def get_model(self, key, name):
        self._auth(key, "model:read", name)
        return self.core.get_model(name)

    def predict(self, key, name, inputs):
        ident = self._auth(key, "model:predict", name)
        result = self.core.predict(name, inputs)
        self.gateway.audit_log.record(ident["owner_id"], "model:predict", name)
        return result

    def runtime_predict(self, key, name, inputs):
        ident = self._auth(key, "model:predict", name)
        result = self.core.runtime_predict(name, inputs)
        self.gateway.audit_log.record(ident["owner_id"], "model:predict", name)
        return result

    def generate(self, key, name, prompt="", **options):
        ident = self._auth(key, "model:generate", name)
        result = self.core.generate(name, prompt, **options)
        self.gateway.audit_log.record(ident["owner_id"], "model:generate", name)
        return result

    def runtime_generate(self, key, name, prompt="", **options):
        ident = self._auth(key, "model:generate", name)
        result = self.core.runtime_generate(name, prompt, **options)
        self.gateway.audit_log.record(ident["owner_id"], "model:generate", name)
        return result

    def train(self, key, name, data, **options):
        ident = self._auth(key, "model:train", name)
        result = self.core.train_universal(name, data, **options)
        self.gateway.audit_log.record(ident["owner_id"], "model:train", name)
        return result

    def train_model(self, key, name, dataset, optimizer, epochs=100, **options):
        ident = self._auth(key, "model:train", name)
        result = self.core.train_model(name, dataset, optimizer, epochs=epochs, **options)
        self.gateway.audit_log.record(ident["owner_id"], "model:train", name)
        return result

    def train_language_model(self, key, name, texts, epochs=50, **options):
        ident = self._auth(key, "model:train", name)
        result = self.core.train_language_model(name, texts, epochs=epochs, **options)
        self.gateway.audit_log.record(ident["owner_id"], "model:train", name)
        return result

    def evaluate(self, key, name, data):
        ident = self._auth(key, "model:evaluate", name)
        result = self.core.evaluate_universal(name, data)
        self.gateway.audit_log.record(ident["owner_id"], "model:evaluate", name)
        return result

    def save_model(self, key, name, path, metadata=None):
        ident = self._auth(key, "model:export", name)
        result = self.core.save_model(name, path, metadata)
        self.gateway.audit_log.record(ident["owner_id"], "model:export", name)
        return result

    def remove_model(self, key, name):
        ident = self._auth(key, "model:delete", name)
        result = self.core.remove_model(name)
        self.gateway.isolation.remove(name, ident["owner_id"])
        self.gateway.audit_log.record(ident["owner_id"], "model:delete", name)
        return result

    def rename_model(self, key, name, new_name):
        ident = self._auth(key, "model:manage", name)
        if self.gateway.isolation.owner_of(new_name) is not None:
            raise ValueError("Destino ja existe.")
        result = self.core.rename_model(name, new_name)
        self.gateway.isolation.remove(name, ident["owner_id"])
        try:
            self.gateway.isolation.register(new_name, ident["owner_id"])
        except Exception:
            self.core.rename_model(new_name, name)
            self.gateway.isolation.register(name, ident["owner_id"])
            raise
        self.gateway.audit_log.record(ident["owner_id"], "model:rename", name, details={"new_name": new_name})
        return result

    def export_amf(self, key, name, path):
        ident = self._auth(key, "model:export", name)
        from amf import export_model
        result = export_model(self.core, name, path)
        self.gateway.audit_log.record(ident["owner_id"], "model:export_amf", name)
        return result

    def import_amf(self, key, name, path):
        ident = self.gateway.authorize(key, "model:create")
        if self.gateway.isolation.owner_of(name) is not None:
            raise ValueError("Nome de modelo ja reservado.")
        from amf import import_model
        model = import_model(self.core, name, path)
        try:
            self.gateway.isolation.register(name, ident["owner_id"])
        except Exception:
            self.core.remove_model(name)
            raise
        self.gateway.audit_log.record(ident["owner_id"], "model:import_amf", name)
        return model
