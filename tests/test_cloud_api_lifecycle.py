"""HTTP lifecycle tests for the authenticated Cloud API."""
import io
import importlib.util
import tempfile
import unittest
from pathlib import Path

from core import AlphaCore
from security import (
    PermissionManager, ModelIsolation, RateLimiter, AuditLog,
    SecurityGateway, SecureAlphaService,
)

FLASK_AVAILABLE = importlib.util.find_spec("flask") is not None
if FLASK_AVAILABLE:
    from cloud_api import FirebaseUIDKeyAdapter, create_app


@unittest.skipUnless(FLASK_AVAILABLE, "Instale requirements-cloud.txt para testar a API Flask.")
class CloudAPILifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        permissions = PermissionManager(base / "permissions.json")
        isolation = ModelIsolation(base / "owners.json")
        audit = AuditLog(base / "audit.jsonl")
        gateway = SecurityGateway(
            FirebaseUIDKeyAdapter(), permissions, RateLimiter(200), audit, isolation
        )
        self.service = SecureAlphaService(AlphaCore(), gateway)
        self.app = create_app(
            self.service, permissions,
            verifier=lambda token: {
                "uid": {"alice-token": "alice", "bob-token": "bob"}[token]
            },
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def auth(token="alice-token"):
        return {"Authorization": "Bearer " + token}

    def test_complete_model_lifecycle_and_owner_isolation(self):
        headers = self.auth()
        created = self.client.post(
            "/api/v1/models", headers=headers,
            json={"name": "lifecycle-model", "layer_sizes": [2, 1], "seed": 7},
        )
        self.assertEqual(created.status_code, 201, created.get_json())

        dataset = [
            [[0.0, 0.0], [0.0]],
            [[0.0, 1.0], [1.0]],
            [[1.0, 0.0], [1.0]],
            [[1.0, 1.0], [2.0]],
        ]
        trained = self.client.post(
            "/api/v1/models/lifecycle-model/train", headers=headers,
            json={"dataset": dataset, "epochs": 2, "batch_size": 1,
                 "optimizer": {"type": "sgd", "learning_rate": 0.01}},
        )
        self.assertEqual(trained.status_code, 200, trained.get_json())
        self.assertIn("training", trained.get_json())

        predicted = self.client.post(
            "/api/v1/models/lifecycle-model/predict", headers=headers,
            json={"inputs": [0.0, 1.0]},
        )
        self.assertEqual(predicted.status_code, 200, predicted.get_json())
        self.assertIn("result", predicted.get_json())

        evaluated = self.client.post(
            "/api/v1/models/lifecycle-model/evaluate", headers=headers,
            json={"dataset": dataset},
        )
        self.assertEqual(evaluated.status_code, 200, evaluated.get_json())
        self.assertIn("evaluation", evaluated.get_json())

        exported = self.client.get(
            "/api/v1/models/lifecycle-model/export", headers=headers,
        )
        self.assertEqual(exported.status_code, 200)
        self.assertTrue(exported.data)
        amf_bytes = exported.data
        exported.close()

        imported = self.client.post(
            "/api/v1/models/lifecycle-copy/import", headers=headers,
            data={"file": (io.BytesIO(amf_bytes), "lifecycle-model.amf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(imported.status_code, 201, imported.get_json())

        bob_list = self.client.get("/api/v1/models", headers=self.auth("bob-token"))
        self.assertEqual(bob_list.status_code, 200)
        self.assertEqual(bob_list.get_json()["models"], [])
        bob_read = self.client.post(
            "/api/v1/models/lifecycle-model/predict", headers=self.auth("bob-token"),
            json={"inputs": [0.0, 1.0]},
        )
        self.assertEqual(bob_read.status_code, 403)

        deleted = self.client.delete("/api/v1/models/lifecycle-model", headers=headers)
        self.assertEqual(deleted.status_code, 200, deleted.get_json())
        remaining = self.client.get("/api/v1/models", headers=headers)
        self.assertEqual(remaining.status_code, 200)
        self.assertEqual(remaining.get_json()["models"], ["lifecycle-copy"])

    def test_invalid_amf_upload_and_invalid_payloads_are_rejected(self):
        bad_json = self.client.post(
            "/api/v1/models", headers=self.auth(), data="not-json",
            content_type="application/json",
        )
        self.assertEqual(bad_json.status_code, 400)

        bad_upload = self.client.post(
            "/api/v1/models/not-a-model/import", headers=self.auth(),
            data={"file": (io.BytesIO(b"not an AMF archive"), "bad.amf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(bad_upload.status_code, 400)

        missing_upload = self.client.post(
            "/api/v1/models/not-a-model/import", headers=self.auth(),
            data={}, content_type="multipart/form-data",
        )
        self.assertEqual(missing_upload.status_code, 400)


if __name__ == "__main__":
    unittest.main()
