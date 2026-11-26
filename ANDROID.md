# AlphaTrainer no Android

A aplicação Android usa Kivy e o motor Python do projeto. O APK não está pré-compilado. A compilação requer Linux/WSL, Java, Android SDK/NDK e Buildozer.

## Configuração da Cloud

O `buildozer.spec` usa `android_app/src` como `source.dir`.

1. Copia `android_app/src/firebase_config.example.py` para `android_app/src/firebase_config.py` e configura a chave pública Firebase.
2. Copia `android_app/src/cloud_config.example.py` para `android_app/src/cloud_config.py` e define o URL HTTPS da API AlphaTrainer.

Depois de iniciar sessão Firebase, abre **Gerir modelos na Cloud**. A interface inclui listar, criar, treinar, avaliar, prever, eliminar e importar/exportar AMF com os seletores nativos de documentos Android.

A API cloud limita o transporte AMF a 1 MiB comprimido e descomprimido. O modelo local mantém o limite definido pelo formato AMF.

## Compilação

```bash
python android_app/prepare_android.py
cd android_app
pip install buildozer
buildozer android debug
```

O APK de depuração será criado em `android_app/bin/` quando o Buildozer terminar. A compilação pode não funcionar diretamente em Termux; recomenda-se Linux/WSL. A primeira compilação descarrega os componentes Android e pode demorar.

O APK não inclui SciPy/Matplotlib por padrão. O motor usa fallback Python puro.
