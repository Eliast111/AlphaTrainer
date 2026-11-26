"""Testes de integração da interface Web e dos fluxos públicos da API."""
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import importlib.util

from core import AlphaCore
from security import (
    PermissionManager, ModelIsolation, RateLimiter, AuditLog,
    SecurityGateway, SecureAlphaService,
)

FLASK_AVAILABLE = importlib.util.find_spec("flask") is not None

if FLASK_AVAILABLE:
    from cloud_api import FirebaseUIDKeyAdapter, create_app


@unittest.skipUnless(FLASK_AVAILABLE, "Instala requirements-cloud.txt para testar a interface/API Flask.")
class CloudWebIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        base = Path(self.temp.name)
        permissions = PermissionManager(base / "permissions.json")
        isolation = ModelIsolation(base / "owners.json")
        audit = AuditLog(base / "audit.jsonl")
        gateway = SecurityGateway(
            FirebaseUIDKeyAdapter(), permissions, RateLimiter(100),
            audit, isolation,
        )
        self.service = SecureAlphaService(AlphaCore(), gateway)
        self.app = create_app(
            self.service, permissions,
            verifier=lambda token: {"uid": "web-test-user"} if token == "valid" else (_ for _ in ()).throw(ValueError()),
        )
        self.client = self.app.test_client()
        self.headers = {"Authorization": "Bearer valid"}

    def tearDown(self):
        self.temp.cleanup()

    def test_cloud_dashboard_and_assets_are_served(self):
        page = self.client.get("/")
        self.addCleanup(page.close)
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"AlphaTrainer", page.data)

        alpha_asset = self.client.get("/assets/alpha_cloud.js")
        self.addCleanup(alpha_asset.close)
        self.assertEqual(alpha_asset.status_code, 200)

        dashboard_asset = self.client.get("/assets/cloud_dashboard.js")
        self.addCleanup(dashboard_asset.close)
        self.assertEqual(dashboard_asset.status_code, 200)

    def test_public_config_contains_only_public_firebase_fields(self):
        with patch.dict(os.environ, {
            "ALPHATRAINER_FIREBASE_API_KEY": "public-web-key",
            "ALPHATRAINER_FIREBASE_PROJECT_ID": "alpha-test",
            "ALPHATRAINER_FIREBASE_AUTH_DOMAIN": "alpha-test.firebaseapp.com",
            "ALPHATRAINER_FIREBASE_APP_ID": "1:123:web:abc",
            "ALPHATRAINER_PRIVATE_SECRET": "must-not-leak",
        }, clear=False):
            response = self.client.get("/api/v1/public-config")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            set(response.json["firebase"]),
            {"apiKey", "authDomain", "projectId", "appId"},
        )
        self.assertNotIn("must-not-leak", response.get_data(as_text=True))

    def test_public_config_reports_missing_web_configuration(self):
        with patch.dict(os.environ, {}, clear=True):
            response = self.client.get("/api/v1/public-config")
        self.assertEqual(response.status_code, 503)

    def test_create_predict_train_evaluate_amf_and_delete(self):
        created = self.client.post(
            "/api/v1/models", headers=self.headers,
            json={
                "name": "web-model",
                "layer_sizes": [2, 4, 1],
                "activation": "tanh",
                "output_activation": "sigmoid",
                "seed": 7,
            },
        )
        self.assertEqual(created.status_code, 201)

        prediction = self.client.post(
            "/api/v1/models/web-model/predict", headers=self.headers,
            json={"inputs": [0, 1]},
        )
        self.assertEqual(prediction.status_code, 200)
        self.assertEqual(len(prediction.json["result"]), 1)

        dataset = [
            [[0, 0], [0]], [[0, 1], [1]],
            [[1, 0], [1]], [[1, 1], [0]],
        ]
        trained = self.client.post(
            "/api/v1/models/web-model/train", headers=self.headers,
            json={
                "dataset": dataset, "epochs": 2, "batch_size": 1,
                "optimizer": {"type": "adam", "learning_rate": 0.001},
                "seed": 7,
            },
        )
        self.assertEqual(trained.status_code, 200, trained.get_data(as_text=True))

        evaluated = self.client.post(
            "/api/v1/models/web-model/evaluate", headers=self.headers,
            json={"dataset": dataset},
        )
        self.assertEqual(evaluated.status_code, 200, evaluated.get_data(as_text=True))

        exported = self.client.get(
            "/api/v1/models/web-model/export", headers=self.headers,
        )
        self.addCleanup(exported.close)
        self.assertEqual(exported.status_code, 200)
        exported_data = exported.get_data()
        self.assertTrue(exported_data.startswith(b"PK"))

        imported = self.client.post(
            "/api/v1/models/web-model-copy/import",
            headers=self.headers,
            data={"file": (io.BytesIO(exported_data), "model.amf")},
            content_type="multipart/form-data",
        )
        self.assertEqual(imported.status_code, 201, imported.get_data(as_text=True))

        listing = self.client.get("/api/v1/models", headers=self.headers)
        self.assertEqual(set(listing.json["models"]), {"web-model", "web-model-copy"})

        deleted = self.client.delete(
            "/api/v1/models/web-model-copy", headers=self.headers,
        )
        self.assertEqual(deleted.status_code, 200)


class ClientAssetTests(unittest.TestCase):
    def test_web_client_and_dashboard_expose_required_workflows(self):
        root = Path(__file__).resolve().parents[1]
        client = (root / "web" / "alpha_cloud.js").read_text(encoding="utf-8")
        dashboard = (root / "web" / "cloud_dashboard.js").read_text(encoding="utf-8")
        for operation in ("listModels", "createModel", "predict", "train", "evaluate", "exportAMF", "importAMF", "deleteModel"):
            self.assertIn(operation, client)
        for control in ('"login"', '"register"', '"predict"', '"train"', '"evaluate"', '"import-amf"', '"export-amf"', '"delete-model"'):
            self.assertIn(control, dashboard)

    def test_android_cloud_screen_contains_predict_and_amf_actions(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "android_app" / "src" / "main.py").read_text(encoding="utf-8")
        for operation in ("predict_cloud_model", "open_amf_import_picker", "open_amf_export_picker", "_handle_amf_import", "_handle_amf_export"):
            self.assertIn(operation, source)


if __name__ == "__main__":
    unittest.main()
