"""
AlphaTrainer — ponto de entrada CLI e WSGI.

CLI:
  python main.py
  python main.py demo xor

Vercel:
  A Vercel importa a variável global `app`.
  O servidor Waitress continua reservado ao arranque local via serve_cloud.py.
"""

import sys

# A aplicação cloud é criada uma única vez e exportada para a Vercel.
# Em instalações locais sem as dependências cloud opcionais, o CLI continua
# disponível; a publicação cloud deve instalar Flask via requirements.txt.
try:
    from serve_cloud import app
except (ImportError, RuntimeError):
    app = None

from cli.commands import run
from cli.interactive import Menu


def main(argv=None):
    code = run(argv)

    if code is not None:
        return code

    try:
        Menu().run()
    except KeyboardInterrupt:
        print("\nAlphaTrainer encerrado.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
