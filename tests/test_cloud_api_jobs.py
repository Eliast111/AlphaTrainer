import importlib.util
import tempfile
import time
import unittest
from pathlib import Path

from core import AlphaCore
from security import (PermissionManager, ModelIsolation, RateLimiter, AuditLog,
                      SecurityGateway, SecureAlphaService)

FLASK_AVAILABLE = importlib.util.find_spec("flask") is not None
if FLASK_AVAILABLE:
    from cloud_api import FirebaseUIDKeyAdapter, create_app


@unittest.skipUnless(FLASK_AVAILABLE, "Instale requirements-cloud.txt para testar a API Flask.")
class CloudAPIJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        permissions = PermissionManager(base / "permissions.json")
        isolation = ModelIsolation(base / "owners.json")
        gateway = SecurityGateway(FirebaseUIDKeyAdapter(), permissions, RateLimiter(100),
                                  AuditLog(base / "audit.jsonl"), isolation)
        service = SecureAlphaService(AlphaCore(), gateway)
        service.cloud_data_dir = base
        self.app = create_app(service, permissions,
                              verifier=lambda token: {"uid": {"alice": "alice", "bob": "bob"}[token]})
        self.client = self.app.test_client()

    def tearDown(self):
        self.app.extensions["alpha_cloud_jobs"].close()
        self.tmp.cleanup()

    def auth(self, uid="alice"):
        return {"Authorization": "Bearer " + uid}

    def test_async_training_job_lifecycle_and_owner_isolation(self):
        created = self.client.post("/api/v1/models", headers=self.auth(),
                                   json={"name": "job-model", "layer_sizes": [2, 1]})
        self.assertEqual(created.status_code, 201, created.get_json())
        body = {"dataset": [[[0.0, 0.0], [0.0]], [[0.0, 1.0], [1.0]],
                            [[1.0, 0.0], [1.0]], [[1.0, 1.0], [2.0]]],
                "epochs": 2, "optimizer": {"type": "sgd", "learning_rate": 0.01}}
        submitted = self.client.post("/api/v1/models/job-model/train-jobs",
                                     headers=self.auth(), json=body)
        self.assertEqual(submitted.status_code, 202, submitted.get_json())
        job_id = submitted.get_json()["job"]["id"]
        self.assertEqual(self.client.get("/api/v1/jobs/" + job_id,
                                         headers=self.auth("bob")).status_code, 404)
        deadline = time.time() + 5
        job = None
        while time.time() < deadline:
            response = self.client.get("/api/v1/jobs/" + job_id, headers=self.auth())
            self.assertEqual(response.status_code, 200, response.get_json())
            job = response.get_json()["job"]
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.02)
        self.assertEqual(job["status"], "completed", job)
        self.assertIsNotNone(job["result"])
        self.assertEqual(self.client.get("/api/v1/jobs", headers=self.auth()).status_code, 200)

    def test_invalid_training_job_payload_rejected(self):
        self.client.post("/api/v1/models", headers=self.auth(),
                         json={"name": "job-invalid", "layer_sizes": [2, 1]})
        response = self.client.post("/api/v1/models/job-invalid/train-jobs",
                                    headers=self.auth(), json={"dataset": [], "epochs": 2})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
