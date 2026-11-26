"""Exemplo de criacao, treino, previsao e avaliacao com o SDK publico."""

from core.alpha_core import AlphaCore
from learning.optimizer import GradientDescent
from sdk import DeveloperSDK

core = AlphaCore()
sdk = DeveloperSDK(core)

sdk.create_dense_model("ExemploSDK", [1, 1], activation="linear")
dataset = sdk.dataset([([1.0], [2.0]), ([2.0], [4.0])])
result = sdk.train_and_evaluate(
    "ExemploSDK", dataset,
    optimizer=GradientDescent(learning_rate=0.01),
    epochs=5,
)
print("Treino:", result["training"]["epochs"])
print("Previsao:", sdk.predict("ExemploSDK", [3.0]))
print("Modelo:", sdk.model_card("ExemploSDK")["format"])
