"""Cliente Android/Web para a API AlphaTrainer autenticada por Firebase."""
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

class AlphaAPIError(RuntimeError):
    pass

class AlphaCloudAPI:
    def __init__(self, base_url, token_provider, timeout=20):
        base_url = str(base_url or "").strip().rstrip("/")
        if not (base_url.startswith("https://") or base_url.startswith("http://127.0.0.1") or base_url.startswith("http://localhost")):
            raise ValueError("A API remota exige HTTPS.")
        if not callable(token_provider):
            raise TypeError("token_provider deve ser uma função.")
        self.base_url = base_url
        self.token_provider = token_provider
        self.timeout = timeout

    def _request(self, method, path, payload=None):
        token = self.token_provider()
        if not token:
            raise AlphaAPIError("Inicia sessão para aceder à API AlphaTrainer.")
        body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
        req = Request(self.base_url + path, data=body, method=method,
                      headers={"Authorization": "Bearer " + token,
                               "Accept": "application/json",
                               "Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=self.timeout) as response:
                data = response.read(1024 * 1024 + 1)
            if len(data) > 1024 * 1024:
                raise AlphaAPIError("Resposta da API demasiado grande.")
            return json.loads(data.decode("utf-8")) if data else {}
        except HTTPError as exc:
            try:
                detail = json.loads(exc.read(8192).decode("utf-8")).get("error", "Erro HTTP")
            except Exception:
                detail = "Erro HTTP " + str(exc.code)
            raise AlphaAPIError(detail) from exc
        except (URLError, TimeoutError, ValueError) as exc:
            raise AlphaAPIError("Não foi possível contactar a API AlphaTrainer.") from exc

    def list_models(self):
        return self._request("GET", "/api/v1/models").get("models", [])

    def create_model(self, name, layer_sizes, **options):
        payload = {"name": name, "layer_sizes": layer_sizes}
        payload.update(options)
        return self._request("POST", "/api/v1/models", payload)

    def predict(self, name, inputs):
        from urllib.parse import quote
        return self._request("POST", "/api/v1/models/" + quote(name, safe="") + "/predict",
                             {"inputs": inputs})

    def delete_model(self, name):
        from urllib.parse import quote
        return self._request("DELETE", "/api/v1/models/" + quote(name, safe=""))
    def train(self, name, dataset, epochs=10, optimizer=None, **options):
        from urllib.parse import quote
        payload = {"dataset": dataset, "epochs": epochs, "optimizer": optimizer or {"type": "adam"}}
        payload.update(options)
        return self._request("POST", "/api/v1/models/" + quote(name, safe="") + "/train", payload)

    def submit_train_job(self, name, dataset, epochs=10, optimizer=None, **options):
        from urllib.parse import quote
        payload = {"dataset": dataset, "epochs": epochs, "optimizer": optimizer or {"type": "adam"}}
        payload.update(options)
        return self._request("POST", "/api/v1/models/" + quote(name, safe="") + "/train-jobs", payload)

    def list_jobs(self):
        return self._request("GET", "/api/v1/jobs").get("jobs", [])

    def get_job(self, job_id):
        from urllib.parse import quote
        return self._request("GET", "/api/v1/jobs/" + quote(job_id, safe="")).get("job")

    def cancel_job(self, job_id):
        from urllib.parse import quote
        return self._request("DELETE", "/api/v1/jobs/" + quote(job_id, safe=""))

    def evaluate(self, name, dataset):
        from urllib.parse import quote
        return self._request("POST", "/api/v1/models/" + quote(name, safe="") + "/evaluate",
                             {"dataset": dataset})

    def export_amf(self, name, destination):
        from urllib.parse import quote
        token = self.token_provider()
        if not token:
            raise AlphaAPIError("Inicia sessão para aceder à API AlphaTrainer.")
        req = Request(self.base_url + "/api/v1/models/" + quote(name, safe="") + "/export",
                      headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.alphatrainer.amf"})
        try:
            with urlopen(req, timeout=self.timeout) as response:
                data = response.read(1024 * 1024 + 1)
            if len(data) > 1024 * 1024:
                raise AlphaAPIError("Ficheiro AMF excede o limite de 1 MiB.")
            with open(destination, "wb") as output:
                output.write(data)
            return destination
        except HTTPError as exc:
            raise AlphaAPIError("Falha ao exportar AMF (HTTP " + str(exc.code) + ").") from exc
        except (OSError, URLError, TimeoutError) as exc:
            raise AlphaAPIError("Não foi possível exportar o modelo AMF.") from exc

    def import_amf(self, name, source):
        from urllib.parse import quote
        token = self.token_provider()
        if not token:
            raise AlphaAPIError("Inicia sessão para aceder à API AlphaTrainer.")
        boundary = "----AlphaTrainerAMFBoundary7MA4YWxkTrZu0gW"
        filename = "model.amf"
        with open(source, "rb") as stream:
            payload = stream.read(1024 * 1024 + 1)
        if len(payload) > 1024 * 1024:
            raise AlphaAPIError("Ficheiro AMF excede o limite de 1 MiB.")
        body = (
            ("--" + boundary + "\r\n").encode() +
            b'Content-Disposition: form-data; name="file"; filename="' + filename.encode() + b'"\r\n' +
            b"Content-Type: application/vnd.alphatrainer.amf\r\n\r\n" + payload +
            ("\r\n--" + boundary + "--\r\n").encode()
        )
        req = Request(self.base_url + "/api/v1/models/" + quote(name, safe="") + "/import",
                      data=body, method="POST", headers={
                          "Authorization": "Bearer " + token,
                          "Content-Type": "multipart/form-data; boundary=" + boundary,
                          "Accept": "application/json"})
        try:
            with urlopen(req, timeout=self.timeout) as response:
                return json.loads(response.read(8192).decode("utf-8"))
        except HTTPError as exc:
            try:
                detail = json.loads(exc.read(8192).decode("utf-8")).get("error", "Erro HTTP")
            except Exception:
                detail = "Erro HTTP " + str(exc.code)
            raise AlphaAPIError(detail) from exc
        except (URLError, TimeoutError, ValueError) as exc:
            raise AlphaAPIError("Não foi possível importar o modelo AMF.") from exc
