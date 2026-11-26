# AlphaTrainer Web

O projeto contém duas interfaces distintas:

- **Dashboard local** (`webapp.py`): treino e gestão local, limitado a `127.0.0.1:8765`.
- **AlphaTrainer Cloud** (`serve_cloud.py`): interface Web Firebase ligada à API cloud autenticada, servida na raiz `/` do serviço cloud.

Para usar apenas o dashboard local:

```bash
python -m pip install -r requirements-web.txt
python webapp.py
```

Para preparar a interface Web ligada à API, configurar o servidor, Firebase Web e HTTPS conforme `web/DEPLOYMENT.md`. A interface Cloud suporta autenticação, modelos, previsão, treino, avaliação e importação/exportação AMF.

Não expor o servidor Flask de desenvolvimento à Internet.
