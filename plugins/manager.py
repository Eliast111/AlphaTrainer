"""Fachada de gestao de plugins com ativacao e permissoes explicitas."""

from models.plugins import PluginRegistry


class PluginManager:
    """Gere plugins registados pela aplicacao, sem descoberta de codigo externo."""

    def __init__(self, registry=None):
        self.registry = registry if registry is not None else PluginRegistry()
        if not callable(getattr(self.registry, "register", None)):
            raise TypeError("Registry de plugins invalido.")

    def register(self, name, builder, version="1.0.0", permissions=()):
        """Regista um plugin desativado por defeito; requer ativacao explicita."""
        return self.registry.register(
            name, builder, version=version, permissions=permissions,
            enabled=False, granted_permissions=()
        )

    def enable(self, name, granted_permissions=()):
        return self.registry.enable(name, granted_permissions)

    def disable(self, name):
        return self.registry.disable(name)

    def create(self, name, **config):
        return self.registry.create(name, **config)

    def list_plugins(self):
        return self.registry.list_info()

    def remove(self, name):
        return self.registry.unregister(name)
