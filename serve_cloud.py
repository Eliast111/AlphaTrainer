"""Arranque WSGI da API AlphaTrainer.

Exige requirements-cloud.txt e credenciais Firebase configuradas no servidor.
Usar um único processo WSGI por diretório de dados nesta versão.
"""
from cloud_api import create_app

app = create_app()
job_manager = app.extensions["alpha_cloud_jobs"]

if __name__ == "__main__":
    from waitress import serve

    # Waitress escuta apenas localmente; colocar proxy HTTPS à frente.
    job_manager.start()  # Recupera e processa tarefas queued após reinício.
    try:
        serve(app, host="127.0.0.1", port=8766, threads=8)
    finally:
        # Dá tempo ao callback de treino para cancelar cooperativamente.
        job_manager.close(timeout=30)
