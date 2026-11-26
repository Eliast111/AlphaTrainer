import tempfile
import unittest
from pathlib import Path
import importlib.util

from core import AlphaCore
from security import PermissionManager, ModelIsolation, RateLimiter, AuditLog, SecurityGateway, SecureAlphaService

FLASK_AVAILABLE = importlib.util.find_spec("flask") is not None
if FLASK_AVAILABLE:
    from cloud_api import FirebaseUIDKeyAdapter, create_app

@unittest.skipUnless(FLASK_AVAILABLE, "Instale requirements-cloud.txt para testar a API Flask.")
class CloudAPITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        permissions = PermissionManager(base / "permissions.json")
        isolation = ModelIsolation(base / "owners.json")
        audit = AuditLog(base / "audit.jsonl")
        gateway = SecurityGateway(FirebaseUIDKeyAdapter(), permissions,
                                 RateLimiter(100), audit, isolation)
        service = SecureAlphaService(AlphaCore(), gateway)
        self.service = service
        self.app = create_app(service, permissions,
                              verifier=lambda token: {"uid": {"alice-token": "alice", "bob-token": "bob"}[token]})
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def auth(self, token):
        return {"Authorization": "Bearer " + token}

    def test_requires_verified_token(self):
        self.assertEqual(self.client.get("/api/v1/models").status_code, 401)
        self.assertEqual(self.client.get("/api/v1/models", headers=self.auth("bad")).status_code, 401)

    def test_owner_isolation(self):
        response = self.client.post("/api/v1/models", headers=self.auth("alice-token"),
                                    json={"name": "private-model", "layer_sizes": [2, 1]})
        self.assertEqual(response.status_code, 201)
        alice = self.client.get("/api/v1/models", headers=self.auth("alice-token"))
        bob = self.client.get("/api/v1/models", headers=self.auth("bob-token"))
        self.assertEqual(alice.json["models"], ["private-model"])
        self.assertEqual(bob.json["models"], [])

    def test_rate_limit_returns_429(self):
        self.service.gateway.rate_limiter.limit = 1
        first = self.client.get("/api/v1/models", headers=self.auth("alice-token"))
        second = self.client.get("/api/v1/models", headers=self.auth("alice-token"))
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 429)

    def test_invalid_architecture_rejected(self):
        response = self.client.post("/api/v1/models", headers=self.auth("alice-token"),
                                    json={"name": "bad", "layer_sizes": [2, 0]})
        self.assertEqual(response.status_code, 400)

if __name__ == "__main__":
    unittest.main()
