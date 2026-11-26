"""Registo de plugins em processo; nunca importa codigo a partir de ficheiros."""

import re


_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?$")


class PluginRegistry:
    """Catalogo de builders fornecidos explicitamente pela aplicacao.

    Registar um callable e uma acao explicita de confianca. O registry nunca
    descobre, importa ou executa ficheiros externos automaticamente.
    """

    def __init__(self):
        self._plugins = {}

    def register(self, name, builder, version="1.0.0", permissions=(),
                 enabled=True, granted_permissions=()):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Nome do plugin invalido.")
        if not callable(builder):
            raise TypeError("O construtor do plugin deve ser callable.")
        if name in self._plugins:
            raise ValueError("Plugin ja registado: " + name)
        if not isinstance(version, str) or not _VERSION.fullmatch(version):
            raise ValueError("Versao invalida; use o formato X.Y.Z.")
        required = self._validate_permissions(permissions)
        granted = self._validate_permissions(granted_permissions)
        if not isinstance(enabled, bool):
            raise TypeError("enabled deve ser booleano.")
        if enabled and not required.issubset(granted):
            # Plugins sem permissoes mantem compatibilidade com a API antiga.
            if required:
                raise PermissionError("Permissoes do plugin nao foram concedidas.")
        self._plugins[name] = {
            "builder": builder,
            "version": version,
            "permissions": frozenset(required),
            "granted_permissions": frozenset(granted),
            "enabled": enabled,
        }
        return self.info(name)

    def create(self, name, **config):
        item = self._get(name)
        if not item["enabled"]:
            raise RuntimeError("Plugin desativado: " + name)
        missing = item["permissions"] - item["granted_permissions"]
        if missing:
            raise PermissionError("Permissoes em falta: " + ", ".join(sorted(missing)))
        return item["builder"](**config)

    def list_plugins(self):
        return sorted(self._plugins)

    def info(self, name):
        item = self._get(name)
        return {
            "name": name,
            "version": item["version"],
            "permissions": sorted(item["permissions"]),
            "granted_permissions": sorted(item["granted_permissions"]),
            "enabled": item["enabled"],
        }

    def list_info(self):
        return [self.info(name) for name in self.list_plugins()]

    def enable(self, name, granted_permissions=()):
        item = self._get(name)
        granted = self._validate_permissions(granted_permissions)
        missing = item["permissions"] - granted
        if missing:
            raise PermissionError("Permissoes em falta: " + ", ".join(sorted(missing)))
        item["granted_permissions"] = frozenset(granted)
        item["enabled"] = True
        return self.info(name)

    def disable(self, name):
        item = self._get(name)
        item["enabled"] = False
        return self.info(name)

    def unregister(self, name):
        if name not in self._plugins:
            raise KeyError("Plugin desconhecido: " + name)
        return self._plugins.pop(name)["builder"]

    def _get(self, name):
        if not isinstance(name, str) or name not in self._plugins:
            raise KeyError("Plugin desconhecido: " + str(name))
        return self._plugins[name]

    @staticmethod
    def _validate_permissions(permissions):
        if isinstance(permissions, (str, bytes)):
            raise TypeError("Permissoes devem ser uma colecao de nomes.")
        try:
            values = list(permissions)
        except TypeError as error:
            raise TypeError("Permissoes devem ser iteraveis.") from error
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("Nome de permissao invalido.")
        if len(set(values)) != len(values):
            raise ValueError("Permissoes repetidas.")
        return set(values)
