"""Composicao dos componentes reais da Fase 6 com AlphaCore."""

from dataclasses import dataclass

from continuous_learning.manager import ContinuousLearningManager
from continuous_learning.knowledge_bridge import KnowledgeTrainingBridge
from knowledge import KnowledgeManager
from memory import MemoryStore


def build_continuous_learning_manager(alpha_core):
    """Cria o gestor usando os motores reais de uma instancia AlphaCore."""
    required = ("model_manager", "training_engine", "evaluation_engine")
    missing = [name for name in required if not hasattr(alpha_core, name)]
    if missing:
        raise TypeError("AlphaCore incompativel; faltam: " + ", ".join(missing))

    if not callable(getattr(alpha_core.training_engine, "train", None)):
        raise TypeError("training_engine deve implementar train().")
    if not callable(getattr(alpha_core.evaluation_engine, "evaluate", None)):
        raise TypeError("evaluation_engine deve implementar evaluate().")
    if not callable(getattr(alpha_core.model_manager, "duplicate", None)):
        raise TypeError("model_manager deve implementar duplicate().")
    if not hasattr(getattr(alpha_core.model_manager, "registry", None), "models"):
        raise TypeError("model_manager deve expor o registry de modelos.")

    return ContinuousLearningManager(
        alpha_core.model_manager,
        alpha_core.training_engine,
        alpha_core.evaluation_engine,
    )

@dataclass
class Phase6System:
    """Componentes coordenados da Fase 6, sem iniciar treino automaticamente."""

    memory: MemoryStore
    knowledge: KnowledgeManager
    continuous_learning: ContinuousLearningManager
    training_bridge: KnowledgeTrainingBridge


def build_phase6_system(alpha_core, memory_path=None):
    """Monta memoria, rececao de conhecimento e aprendizagem continua."""
    memory = MemoryStore(memory_path)
    knowledge = KnowledgeManager(memory)
    continuous = build_continuous_learning_manager(alpha_core)
    bridge = KnowledgeTrainingBridge(knowledge, continuous)
    return Phase6System(memory, knowledge, continuous, bridge)
