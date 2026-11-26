"""API HTTPS para Web/Android: Firebase ID token verificado no servidor.

Nao iniciar o servidor Flask de desenvolvimento em producao. Publicar atras de
proxy/WSGI com HTTPS e variaveis secretas configuradas.
"""
import json
import math
import os
import re
import base64
import tempfile
import zipfile
import urllib.parse
import urllib.request
import urllib.error
import threading
from pathlib import Path
from functools import wraps

try:
    from flask import Flask, g, jsonify, request, send_file
except ImportError:  # Permite testar o verificador Firebase sem instalar a camada HTTP.
    Flask = None
    g = jsonify = request = send_file = None

from core import AlphaCore
from security import (PermissionManager, ModelIsolation, RateLimiter,
                      AuditLog, SecurityGateway, SecureAlphaService)
from security.permissions import PermissionError as AlphaPermissionError
from security.limits import RateLimitError
from learning.optimizer import GradientDescent, Momentum, Adam
from persistence.manager import PersistenceManager
from data.dataset import Dataset
from cloud.jobs import CloudJobManager, CloudJobError

MAX_TRAINING_SAMPLES = 128
MAX_EPOCHS = 100
MAX_API_PARAMETERS = 50_000
MAX_BATCH_SIZE = 128
MAX_AMF_UPLOAD = 1 * 1024 * 1024  # Mantem o limite HTTP global de 1 MiB.
MAX_VECTOR_SIZE = 4096

def _finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False

def _valid_dataset(data):
    if not isinstance(data, list) or not 1 <= len(data) <= MAX_TRAINING_SAMPLES:
        return False
    for sample in data:
        if not isinstance(sample, list) or len(sample) != 2:
            return False
        inputs, targets = sample
        if (not isinstance(inputs, list) or not isinstance(targets, list)
                or not 1 <= len(inputs) <= MAX_VECTOR_SIZE
                or not 1 <= len(targets) <= MAX_VECTOR_SIZE
                or not all(_finite_number(x) for x in inputs + targets)):
            return False
    return True

def _json_result(value):
    # Recusa NaN/Infinity e objetos que o cliente nao consiga interpretar.
    return json.loads(json.dumps(value, allow_nan=False))

def _validate_cloud_amf(path):
    # O AMF local suporta ficheiros maiores; a API pública mantém 1 MiB
    # também no conteúdo descomprimido para evitar ZIP bombs.
    try:
        if os.path.getsize(path) > MAX_AMF_UPLOAD:
            raise ValueError("Ficheiro AMF excede o limite de 1 MiB da API.")
        with zipfile.ZipFile(path, "r") as archive:
            infos = archive.infolist()
            if sorted(item.filename for item in infos) != ["manifest.json", "model.json"]:
                raise ValueError("Conteúdo AMF inválido.")
            if any(item.file_size > MAX_AMF_UPLOAD for item in infos):
                raise ValueError("Conteúdo AMF descomprimido excede 1 MiB.")
            if sum(item.file_size for item in infos) > MAX_AMF_UPLOAD:
                raise ValueError("Conteúdo AMF descomprimido excede 1 MiB.")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError("Arquivo AMF inválido.") from exc


USER_SCOPES = [
    "model:create", "model:list", "model:read", "model:predict",
    "model:generate", "model:train", "model:evaluate", "model:export",
    "model:delete", "model:manage",
]

class FirebaseUIDKeyAdapter:
    """Adapta um UID já verificado a identidade interna; nunca aceita UID do body."""
    def validate(self, uid, required_scope=None):
        if not isinstance(uid, str) or not uid:
            raise ValueError("Identidade Firebase inválida.")
        if required_scope and required_scope not in USER_SCOPES:
            raise ValueError("Scope não permitido.")
        return {"key_id": "firebase:" + uid, "owner_id": uid,
                "scopes": list(USER_SCOPES)}

    def create(self, *args, **kwargs):
        raise RuntimeError("API Keys administrativas não estão disponíveis na API pública.")

    def revoke(self, *args, **kwargs):
        raise RuntimeError("Revogação administrativa apenas no backend.")


def _firebase_verifier():
    """Valida Firebase ID tokens usando a API REST oficial."""
    def verify(token):
        api_key = (
            os.environ.get("ALPHATRAINER_FIREBASE_API_KEY")
            or os.environ.get("FIREBASE_API_KEY")
        )
        if not api_key:
            raise RuntimeError("ALPHATRAINER_FIREBASE_API_KEY não configurada.")

        url = (
            "https://identitytoolkit.googleapis.com/v1/accounts:lookup?"
            + urllib.parse.urlencode({"key": api_key})
        )
        payload = json.dumps({"idToken": token}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
            raise ValueError("Token Firebase inválido ou serviço indisponível.")
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ValueError("Resposta Firebase inválida.")

        users = result.get("users", [])
        if not users:
            raise ValueError("Utilizador Firebase não encontrado.")

        user = users[0]
        uid = user.get("localId")
        if not uid:
            raise ValueError("UID Firebase ausente.")

        if user.get("disabled") is True:
            return {"uid": uid, "disabled": True}

        # O endpoint Firebase já validou a assinatura e a validade do token.
        # auth_time é comparado com validSince para detetar tokens revogados.
        try:
            parts = token.split(".")
            if len(parts) != 3:
                raise ValueError()
            encoded = parts[1] + "=" * (-len(parts[1]) % 4)
            claims = json.loads(base64.urlsafe_b64decode(encoded))
            auth_time = float(claims["auth_time"])
            valid_since = float(user.get("validSince", 0) or 0)
        except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError):
            raise ValueError("Claims Firebase inválidas.")

        if auth_time < valid_since:
            raise ValueError("Token Firebase revogado.")

        return {"uid": uid, "disabled": False}

    return verify


def build_cloud_service(data_dir=None):
    base = Path(data_dir or os.environ.get("ALPHATRAINER_DATA_DIR", Path.home() / ".alphatrainer"))
    base.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(base, 0o700)
    except OSError:
        pass
    permissions = PermissionManager(base / "permissions.json")
    isolation = ModelIsolation(base / "model_owners.json")
    audit = AuditLog(base / "audit.jsonl")
    gateway = SecurityGateway(FirebaseUIDKeyAdapter(), permissions,
                              RateLimiter(limit=60, window_seconds=60, storage_path=base / "rate_limits.sqlite3"), audit, isolation)
    core = AlphaCore()
    service = SecureAlphaService(core, gateway)

    # Estado cloud isolado da persistencia usada pela CLI/local.
    persistence = PersistenceManager(base / "persistence")
    service.cloud_datasets = persistence.load_all(core)
    # Só reconciliar quando a leitura do manifesto terminou sem avisos.
    # Se a recuperação estiver incompleta/corrompida, preservar os proprietarios
    # evita apagar direitos de acesso por engano.
    if not persistence.warnings:
        isolation.reconcile(core.list_models())
    service.persistence_manager = persistence
    service.cloud_data_dir = base
    service.training_limiter = RateLimiter(limit=5, window_seconds=3600,
                                           storage_path=base / "training_limits.sqlite3")
    return service, permissions


def _delete_cloud_model(service, uid, name):
    """Elimina um modelo apenas depois de publicar a persistencia sem ele.

    Se a gravacao falhar, restaura modelo, adaptador, metadados e dataset,
    mantendo tambem o registo de propriedade intacto.
    """
    ident = service._auth(uid, "model:delete", name)
    core = service.core
    manager = getattr(core, "model_manager", None)
    model = core.get_model(name)
    adapter = manager.adapter_for(name) if manager is not None else None
    metadata = manager.export_metadata(name) if manager is not None else None
    datasets = getattr(service, "cloud_datasets", {})
    had_dataset = name in datasets
    dataset = datasets.get(name)

    core.remove_model(name)
    if had_dataset:
        datasets.pop(name, None)

    try:
        persist = getattr(service, "persistence_manager", None)
        if persist is not None:
            persist.save_all(core, datasets)
    except Exception:
        # O manifesto anterior continua a ser a versao publicada. Repor o
        # estado em memoria e nao tocar no proprietario permite continuar.
        core.register_model(name, model, adapter=adapter)
        if metadata is not None:
            manager.restore_metadata(name, metadata)
        if had_dataset:
            datasets[name] = dataset
        raise

    service.gateway.isolation.remove(name, ident["owner_id"])
    service.gateway.audit_log.record(ident["owner_id"], "model:delete", name)
    return True


def create_app(service=None, permissions=None, verifier=None):
    if Flask is None:
        raise RuntimeError("A API HTTP requer Flask. Instala requirements-cloud.txt.")
    if service is None or permissions is None:
        service, permissions = build_cloud_service()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024
    fallback_jobs_dir = Path(tempfile.gettempdir()) / ("alpha-cloud-" + str(id(service)))
    jobs_dir = Path(getattr(service, "cloud_data_dir", fallback_jobs_dir))
    jobs_dir.mkdir(parents=True, exist_ok=True)

    def run_training_job(job, report_progress):
        payload = job["payload"]
        opt = payload["optimizer"]
        kind = opt["type"]
        if kind == "sgd":
            optimizer = GradientDescent(learning_rate=opt["learning_rate"])
        elif kind == "momentum":
            optimizer = Momentum(learning_rate=opt["learning_rate"], momentum=opt["momentum"])
        else:
            optimizer = Adam(learning_rate=opt["learning_rate"], beta1=opt["beta1"],
                             beta2=opt["beta2"], epsilon=opt["epsilon"])
        options = dict(payload["options"])
        cancelled = {"value": False}
        def on_epoch(epoch, train_loss, val_loss):
            cancelled["value"] = report_progress(epoch, payload["epochs"], {"loss": train_loss})
            return cancelled["value"]
        with training_lock:
            result = service.train_model(job["owner_id"], job["model_name"],
                                         payload["dataset"], optimizer,
                                         epochs=payload["epochs"], callback=on_epoch, **options)
            if hasattr(service, "cloud_datasets"):
                service.cloud_datasets[job["model_name"]] = Dataset(payload["dataset"])
            persist = getattr(service, "persistence_manager", None)
            if persist is not None:
                persist.save_all(service.core, getattr(service, "cloud_datasets", {}))
        output = _json_result(result)
        if cancelled["value"]:
            return {"_alpha_cancelled": True, "training": output}
        return output

    job_manager = CloudJobManager(jobs_dir / "cloud_jobs.sqlite3", run_training_job,
                                  autostart=False)
    training_lock = threading.RLock()
    app.extensions["alpha_cloud_jobs"] = job_manager
    verify = verifier or _firebase_verifier()
    app.extensions["alpha_service"] = service
    allowed_origins = {
        item.strip() for item in os.environ.get("ALPHATRAINER_ALLOWED_ORIGINS", "").split(",")
        if item.strip()
    }

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        origin = request.headers.get("Origin")
        if origin and origin in allowed_origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "Authorization, Content-Type"
            response.headers["Vary"] = "Origin"
        return response

    def require_firebase(required_scope):
        """Autentica o Firebase e exige a permissão específica da rota."""
        def decorator(fn):
            @wraps(fn)
            def wrapped(*args, **kwargs):
                header = request.headers.get("Authorization", "")
                if not header.startswith("Bearer "):
                    return jsonify(error="Autenticação necessária."), 401
                try:
                    claims = verify(header[7:].strip())
                    uid = claims.get("uid")
                    if not uid or claims.get("disabled") is True:
                        return jsonify(error="Conta não autorizada."), 403
                    # Cria permissões iniciais uma única vez; nunca restaura revogações.
                    permissions.ensure_grant(uid, USER_SCOPES)
                    permissions.require(uid, required_scope)
                    g.alpha_uid = uid
                except AlphaPermissionError:
                    return jsonify(error="Permissão insuficiente."), 403
                except Exception:
                    return jsonify(error="Token Firebase inválido ou expirado."), 401
                return fn(*args, **kwargs)
            return wrapped
        return decorator

    def persist_cloud_state():
        """Publica o estado atual; serviços injetados nos testes podem omiti-lo."""
        manager = getattr(service, "persistence_manager", None)
        if manager is None:
            return
        datasets = getattr(service, "cloud_datasets", {})
        manager.save_all(service.core, datasets)

    def fail(exc):
        # Não expor detalhes internos nem caminhos/segredos ao cliente.
        name = type(exc).__name__
        if isinstance(exc, RateLimitError):
            return jsonify(error="Limite de pedidos excedido. Tenta novamente mais tarde."), 429
        if name in {"PermissionError", "APIKeyError"}:
            return jsonify(error="Pedido não autorizado."), 403
        if isinstance(exc, ValueError) and str(exc) in {
            "Nome de modelo ja reservado.", "Modelo ja possui proprietario."
        }:
            return jsonify(error="Já existe um modelo com esse nome."), 409
        if name in {"ValueError", "KeyError", "TypeError"}:
            return jsonify(error="Pedido inválido."), 400
        app.logger.exception("Falha interna na API AlphaTrainer", exc_info=exc)
        return jsonify(error="Erro interno do serviço."), 500

    @app.get("/")
    def cloud_dashboard():
        # Interface cloud servida pela mesma origem da API; evita CORS por defeito.
        return send_file(Path(__file__).resolve().parent / "web" / "cloud_dashboard.html")

    @app.get("/assets/alpha_cloud.js")
    def alpha_cloud_asset():
        return send_file(Path(__file__).resolve().parent / "web" / "alpha_cloud.js",
                         mimetype="text/javascript")

    @app.get("/assets/cloud_dashboard.js")
    def cloud_dashboard_asset():
        return send_file(Path(__file__).resolve().parent / "web" / "cloud_dashboard.js",
                         mimetype="text/javascript")

    @app.get("/api/v1/public-config")
    def public_config():
        # Apenas configuração pública do Firebase Web. Nunca devolver segredos do servidor.
        api_key = (os.environ.get("ALPHATRAINER_FIREBASE_API_KEY")
                   or os.environ.get("FIREBASE_API_KEY", "")).strip()
        project_id = os.environ.get("ALPHATRAINER_FIREBASE_PROJECT_ID", "").strip()
        auth_domain = os.environ.get(
            "ALPHATRAINER_FIREBASE_AUTH_DOMAIN",
            (project_id + ".firebaseapp.com") if project_id else ""
        ).strip()
        app_id = os.environ.get("ALPHATRAINER_FIREBASE_APP_ID", "").strip()
        if not all((api_key, project_id, auth_domain, app_id)):
            return jsonify(error=(
                "Configuração Firebase Web incompleta. Define "
                "ALPHATRAINER_FIREBASE_API_KEY, PROJECT_ID e APP_ID."
            )), 503
        return jsonify(firebase={
            "apiKey": api_key,
            "authDomain": auth_domain,
            "projectId": project_id,
            "appId": app_id,
        })

    @app.get("/api/v1/health")
    def health():
        return jsonify(status="ok", service="AlphaTrainer API", version="v1")

    @app.get("/api/v1/models")
    @require_firebase("model:list")
    def list_models():
        try:
            return jsonify(models=service.list_models(g.alpha_uid))
        except Exception as exc:
            return fail(exc)

    @app.post("/api/v1/models")
    @require_firebase("model:create")
    def create_model():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Corpo JSON inválido."), 400
        name, sizes = body.get("name"), body.get("layer_sizes")
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name) or
            not isinstance(sizes, list) or not 2 <= len(sizes) <= 32 or
            any(not isinstance(x, int) or isinstance(x, bool) or not 1 <= x <= 4096 for x in sizes) or
            sum(a * b for a, b in zip(sizes, sizes[1:])) + sum(sizes[1:]) > MAX_API_PARAMETERS):
            return jsonify(error="Nome ou arquitetura inválida ou demasiado grande."), 400
        seed = body.get("seed", 42)
        if not isinstance(seed, int) or isinstance(seed, bool) or not -(2**31) <= seed <= 2**31 - 1:
            return jsonify(error="Seed inválida."), 400
        try:
            if len(service.list_models(g.alpha_uid)) >= 50:
                return jsonify(error="Limite de 50 modelos por utilizador atingido."), 429
            service.create_model(g.alpha_uid, name, sizes,
                                 activation=body.get("activation", "relu"),
                                 output_activation=body.get("output_activation"),
                                 seed=seed)
            persist_cloud_state()
            return jsonify(created=True, name=name), 201
        except Exception as exc:
            return fail(exc)

    @app.post("/api/v1/models/<name>/predict")
    @require_firebase("model:predict")
    def predict(name):
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Corpo JSON inválido."), 400
        values = body.get("inputs")
        if not isinstance(values, list) or not 1 <= len(values) <= 4096 or any(
            not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) for x in values
        ):
            return jsonify(error="Entradas numéricas inválidas."), 400
        try:
            result = service.predict(g.alpha_uid, name, values)
            return jsonify(result=result)
        except Exception as exc:
            return fail(exc)

    @app.delete("/api/v1/models/<name>")
    @require_firebase("model:delete")
    def delete_model(name):
        try:
            _delete_cloud_model(service, g.alpha_uid, name)
            return jsonify(deleted=True)
        except Exception as exc:
            return fail(exc)

    @app.post("/api/v1/models/<name>/train")
    @require_firebase("model:train")
    def train_model(name):
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Corpo JSON inválido."), 400
        dataset = body.get("dataset")
        epochs = body.get("epochs", 10)
        batch_size = body.get("batch_size", 1)
        loss = body.get("loss", "mse")
        shuffle = body.get("shuffle", True)
        seed = body.get("seed", 0)
        if (not _valid_dataset(dataset)
                or not isinstance(epochs, int) or isinstance(epochs, bool) or not 1 <= epochs <= MAX_EPOCHS
                or not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= MAX_BATCH_SIZE
                or loss not in ("mse", "cross_entropy") or not isinstance(shuffle, bool)
                or not isinstance(seed, int) or isinstance(seed, bool)
                or not -(2**31) <= seed <= 2**31 - 1):
            return jsonify(error="Configuração ou dataset de treino inválido."), 400
        opt = body.get("optimizer", {})
        if not isinstance(opt, dict) or opt.get("type", "adam") not in ("sgd", "momentum", "adam"):
            return jsonify(error="Otimizador inválido."), 400
        try:
            kind = opt.get("type", "adam")
            lr = opt.get("learning_rate", 0.001 if kind == "adam" else 0.01)
            if not _finite_number(lr) or not 1e-7 <= float(lr) <= 1.0:
                return jsonify(error="Learning rate fora dos limites."), 400
            if kind == "sgd":
                optimizer = GradientDescent(learning_rate=lr)
            elif kind == "momentum":
                momentum = opt.get("momentum", 0.9)
                if not _finite_number(momentum) or not 0 <= momentum < 1:
                    return jsonify(error="Momentum inválido."), 400
                optimizer = Momentum(learning_rate=lr, momentum=momentum)
            else:
                beta1, beta2 = opt.get("beta1", 0.9), opt.get("beta2", 0.999)
                epsilon = opt.get("epsilon", 1e-8)
                if (not _finite_number(beta1) or not 0 <= beta1 < 1
                        or not _finite_number(beta2) or not 0 <= beta2 < 1
                        or not _finite_number(epsilon) or epsilon <= 0):
                    return jsonify(error="Parâmetros Adam inválidos."), 400
                optimizer = Adam(learning_rate=lr, beta1=beta1, beta2=beta2, epsilon=epsilon)
            options = {"batch_size": batch_size, "shuffle": shuffle, "seed": seed, "loss": loss}
            if "clip_norm" in body:
                if not _finite_number(body["clip_norm"]) or not 0 < body["clip_norm"] <= 1_000_000:
                    return jsonify(error="clip_norm inválido."), 400
                options["clip_norm"] = body["clip_norm"]
            training_limiter = getattr(service, "training_limiter", None)
            if training_limiter is not None:
                training_limiter.check(g.alpha_uid)
            with training_lock:
                result = service.train_model(g.alpha_uid, name, dataset, optimizer, epochs=epochs, **options)
                if hasattr(service, "cloud_datasets"):
                    service.cloud_datasets[name] = Dataset(dataset)
                persist_cloud_state()
            return jsonify(training=_json_result(result)), 200
        except Exception as exc:
            return fail(exc)

    @app.post("/api/v1/models/<name>/train-jobs")
    @require_firebase("model:train")
    def submit_training_job(name):
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Corpo JSON inválido."), 400
        dataset = body.get("dataset")
        epochs = body.get("epochs", 10)
        batch_size = body.get("batch_size", 1)
        loss = body.get("loss", "mse")
        shuffle = body.get("shuffle", True)
        seed = body.get("seed", 0)
        if (not _valid_dataset(dataset)
                or not isinstance(epochs, int) or isinstance(epochs, bool) or not 1 <= epochs <= MAX_EPOCHS
                or not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= MAX_BATCH_SIZE
                or loss not in ("mse", "cross_entropy") or not isinstance(shuffle, bool)
                or not isinstance(seed, int) or isinstance(seed, bool)
                or not -(2**31) <= seed <= 2**31 - 1):
            return jsonify(error="Configuração ou dataset de treino inválido."), 400
        opt = body.get("optimizer", {})
        if not isinstance(opt, dict) or opt.get("type", "adam") not in ("sgd", "momentum", "adam"):
            return jsonify(error="Otimizador inválido."), 400
        kind = opt.get("type", "adam")
        lr = opt.get("learning_rate", 0.001 if kind == "adam" else 0.01)
        if not _finite_number(lr) or not 1e-7 <= float(lr) <= 1.0:
            return jsonify(error="Learning rate fora dos limites."), 400
        normalized_opt = {"type": kind, "learning_rate": float(lr)}
        if kind == "momentum":
            momentum = opt.get("momentum", 0.9)
            if not _finite_number(momentum) or not 0 <= momentum < 1:
                return jsonify(error="Momentum inválido."), 400
            normalized_opt["momentum"] = float(momentum)
        elif kind == "adam":
            beta1, beta2, epsilon = opt.get("beta1", 0.9), opt.get("beta2", 0.999), opt.get("epsilon", 1e-8)
            if (not _finite_number(beta1) or not 0 <= beta1 < 1
                    or not _finite_number(beta2) or not 0 <= beta2 < 1
                    or not _finite_number(epsilon) or epsilon <= 0):
                return jsonify(error="Parâmetros Adam inválidos."), 400
            normalized_opt.update(beta1=float(beta1), beta2=float(beta2), epsilon=float(epsilon))
        options = {"batch_size": batch_size, "shuffle": shuffle, "seed": seed, "loss": loss}
        if "clip_norm" in body:
            if not _finite_number(body["clip_norm"]) or not 0 < body["clip_norm"] <= 1_000_000:
                return jsonify(error="clip_norm inválido."), 400
            options["clip_norm"] = body["clip_norm"]
        try:
            service._auth(g.alpha_uid, "model:train", name)
            limiter = getattr(service, "training_limiter", None)
            if limiter is not None:
                limiter.check(g.alpha_uid)
            payload = {"dataset": dataset, "epochs": epochs, "optimizer": normalized_opt, "options": options}
            job = job_manager.submit(g.alpha_uid, name, payload)
            job_manager.start()
            return jsonify(job={"id": job["id"], "status": job["status"],
                                "created_at": job["created_at"]}), 202
        except CloudJobError as exc:
            return jsonify(error=str(exc)), 429
        except Exception as exc:
            return fail(exc)

    @app.get("/api/v1/jobs")
    @require_firebase("model:list")
    def list_training_jobs():
        return jsonify(jobs=[{k: v for k, v in job.items() if k != "payload"}
                             for job in job_manager.list(g.alpha_uid)])

    @app.get("/api/v1/jobs/<job_id>")
    @require_firebase("model:list")
    def get_training_job(job_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            return jsonify(error="Identificador de tarefa inválido."), 400
        job = job_manager.get(g.alpha_uid, job_id)
        if job is None:
            return jsonify(error="Tarefa não encontrada."), 404
        job.pop("payload", None)
        return jsonify(job=job)

    @app.delete("/api/v1/jobs/<job_id>")
    @require_firebase("model:train")
    def cancel_training_job(job_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            return jsonify(error="Identificador de tarefa inválido."), 400
        cancelled = job_manager.cancel(g.alpha_uid, job_id)
        if cancelled is None:
            return jsonify(error="Tarefa não encontrada."), 404
        if cancelled is False:
            return jsonify(error="A tarefa já terminou ou não pode ser cancelada."), 409
        if cancelled == "requested":
            return jsonify(cancel_requested=True, id=job_id), 202
        return jsonify(cancelled=True, id=job_id)

    @app.post("/api/v1/models/<name>/evaluate")
    @require_firebase("model:evaluate")
    def evaluate_model(name):
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Corpo JSON inválido."), 400
        dataset = body.get("dataset")
        if not _valid_dataset(dataset):
            return jsonify(error="Dataset de avaliação inválido ou demasiado grande."), 400
        try:
            result = service.evaluate(g.alpha_uid, name, dataset)
            return jsonify(evaluation=_json_result(result)), 200
        except Exception as exc:
            return fail(exc)

    @app.get("/api/v1/models/<name>/export")
    @require_firebase("model:export")
    def export_model(name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
            return jsonify(error="Nome de modelo inválido."), 400
        # O ficheiro temporário é criado fora da pasta pública e removido após envio.
        handle = tempfile.NamedTemporaryFile(prefix="alpha-amf-", suffix=".amf", delete=False)
        path = handle.name
        handle.close()
        try:
            service.export_amf(g.alpha_uid, name, path)
            _validate_cloud_amf(path)
            response = send_file(path, mimetype="application/vnd.alphatrainer.amf",
                                 as_attachment=True, download_name=name + ".amf",
                                 max_age=0)
            response.call_on_close(lambda: os.path.exists(path) and os.unlink(path))
            return response
        except Exception as exc:
            if os.path.exists(path):
                os.unlink(path)
            return fail(exc)

    @app.post("/api/v1/models/<name>/import")
    @require_firebase("model:create")
    def import_model(name):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
            return jsonify(error="Nome de modelo inválido."), 400
        try:
            if len(service.list_models(g.alpha_uid)) >= 50:
                return jsonify(error="Limite de 50 modelos por utilizador atingido."), 429
        except Exception as exc:
            return fail(exc)
        upload = request.files.get("file")
        if upload is None or not upload.filename or not upload.filename.lower().endswith(".amf"):
            return jsonify(error="Envia um ficheiro .amf no campo 'file'."), 400
        handle = tempfile.NamedTemporaryFile(prefix="alpha-import-", suffix=".amf", delete=False)
        path = handle.name
        try:
            total = 0
            with handle:
                while True:
                    chunk = upload.stream.read(64 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_AMF_UPLOAD:
                        raise ValueError("Ficheiro AMF excede o limite de 1 MiB da API.")
                    handle.write(chunk)
            _validate_cloud_amf(path)
            service.import_amf(g.alpha_uid, name, path)
            persist_cloud_state()
            return jsonify(imported=True, name=name), 201
        except Exception as exc:
            return fail(exc)
        finally:
            if os.path.exists(path):
                os.unlink(path)

    return app


if __name__ == "__main__":
    # Apenas localhost para desenvolvimento. Produção exige WSGI + HTTPS.
    create_app().run(host="127.0.0.1", port=8766, debug=False)
