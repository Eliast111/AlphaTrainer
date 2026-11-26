"""Politica deterministica para escolher treino local ou cloud."""
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class ResourcePolicy:
    max_memory_percent: float = 85.0
    max_cpu_load_per_core: float = 0.90
    min_disk_free_mb: float = 100.0
    prefer_local: bool = True
    allow_cloud_fallback: bool = True
    allow_local: bool = True

    def __post_init__(self):
        if not 1.0 <= float(self.max_memory_percent) <= 100.0:
            raise ValueError('max_memory_percent deve estar entre 1 e 100.')
        if float(self.max_cpu_load_per_core) <= 0:
            raise ValueError('max_cpu_load_per_core deve ser positivo.')
        if float(self.min_disk_free_mb) < 0:
            raise ValueError('min_disk_free_mb nao pode ser negativo.')

    def to_dict(self):
        return asdict(self)


class ResourcePolicyError(RuntimeError):
    pass


def local_is_safe(snapshot, policy):
    if snapshot.memory_percent is not None and snapshot.memory_percent >= policy.max_memory_percent:
        return False
    if snapshot.cpu_load_per_core is not None and snapshot.cpu_load_per_core >= policy.max_cpu_load_per_core:
        return False
    if snapshot.disk_free_mb is not None and snapshot.disk_free_mb < policy.min_disk_free_mb:
        return False
    return True


def choose_target(mode, snapshot, policy, cloud_available):
    if mode not in ('auto', 'local', 'cloud'):
        raise ValueError("mode deve ser 'auto', 'local' ou 'cloud'.")
    safe = local_is_safe(snapshot, policy)
    if mode == 'local':
        if not policy.allow_local:
            raise ResourcePolicyError('A aprendizagem local esta desativada.')
        if not safe:
            raise ResourcePolicyError('Recursos locais acima dos limites configurados.')
        return 'local', 'local_forced'
    if mode == 'cloud':
        if not cloud_available:
            raise ResourcePolicyError('Servico cloud indisponivel.')
        return 'cloud', 'cloud_forced'
    if policy.prefer_local and policy.allow_local and safe:
        return 'local', 'local_resources_available'
    if policy.allow_cloud_fallback and cloud_available:
        return 'cloud', 'local_resources_limited' if not safe else 'local_not_preferred'
    if policy.allow_local and safe:
        return 'local', 'cloud_unavailable_fallback_local'
    raise ResourcePolicyError('Nao existem recursos locais seguros nem servico cloud disponivel.')
