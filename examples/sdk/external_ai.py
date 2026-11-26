"""Exemplo de ligacao explicita a uma IA externa ou biblioteca do programador.

Substitua os callbacks pelas funcoes da sua aplicacao. Este exemplo nao faz
pedidos de rede nem requer uma API externa.
"""

from core.alpha_core import AlphaCore
from sdk import DeveloperSDK


def external_predict(values, *, scale=1.0):
    return [float(value) * scale for value in values]


def external_generate(prompt, *, suffix=""):
    return str(prompt) + suffix


sdk = DeveloperSDK(AlphaCore())
sdk.register_external_ai(
    "IAExternaExemplo",
    predict=external_predict,
    generate=external_generate,
)
print(sdk.run_external_ai("IAExternaExemplo", "predict", [1, 2], scale=2))
print(sdk.run_external_ai("IAExternaExemplo", "generate", "Alpha", suffix="Trainer"))
