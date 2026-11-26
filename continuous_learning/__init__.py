"""Ferramentas integradas de memoria e aprendizagem continua."""

from continuous_learning.manager import ContinuousLearningManager, ContinuousLearningError
from continuous_learning.integration import (
    Phase6System,
    build_continuous_learning_manager,
    build_phase6_system,
)
from continuous_learning.knowledge_bridge import (
    KnowledgeTrainingBridge,
    KnowledgeTrainingError,
)

__all__ = [
    "ContinuousLearningManager",
    "ContinuousLearningError",
    "KnowledgeTrainingBridge",
    "KnowledgeTrainingError",
    "Phase6System",
    "build_continuous_learning_manager",
    "build_phase6_system",
]
