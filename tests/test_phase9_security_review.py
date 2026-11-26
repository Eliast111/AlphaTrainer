import tempfile
import unittest
import importlib.util

FLASK_AVAILABLE = importlib.util.find_spec("flask") is not None
from cloud_api import create_app, USER_SCOPES
from security.permissions import PermissionManager, PermissionError as AlphaPermissionError


class FakeService:
    def __init__(self):
        self.calls = []

    def list_models(self, uid):
        self.calls.append(("list", uid))
        return []

    def create_model(self, uid, name, sizes, **options):
        self.calls.append(("create", uid, name, sizes))
        return True

    def predict(self, uid, name, inputs):
        self.calls.append(("predict", uid, name, inputs))
        return [0.5]

    def train_model(self, uid, name, dataset, optimizer, epochs=10, **options):
        self.calls.append(("train", uid, name, dataset, epochs, options))
        return {"epochs_run": epochs, "final_loss": 0.1}

    def evaluate(self, uid, name, dataset):
        self.calls.append(("evaluate", uid, name, dataset))
        return {"metrics": {"mse": 0.1}}

    def import_amf(self, uid, name, path):
        self.calls.append(("import_amf", uid, name))
        return True

    def export_amf(self, uid, name, path):
        import zipfile
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("manifest.json", "{}")
            archive.writestr("model.json", "{}")
        self.calls.append(("export_amf", uid, name))
        return path


@unittest.skipUnless(FLASK_AVAILABLE, "Instale requirements-cloud.txt para testar a API Flask.")
class Phase9SecurityReview(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.permissions = PermissionManager(
            self.temp.name + "/permissions.json"
        )
        self.service = FakeService()

        def verifier(token):
            if token == "invalid":
                raise ValueError("Invalid token")

            if token == "disabled":
                return {"uid": "user-disabled", "disabled": True}

            if token == "user-a":
                return {"uid": "user-a"}

            if token == "user-b":
                return {"uid": "user-b"}

            raise ValueError("Unknown token")

        self.app = create_app(
            service=self.service,
            permissions=self.permissions,
            verifier=verifier
        )
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp.cleanup()

    def test_health_is_available(self):
        response = self.client.get("/api/v1/health")
        self.assertEqual(response.status_code, 200)

    def test_missing_token_is_rejected(self):
        response = self.client.get("/api/v1/models")
        self.assertEqual(response.status_code, 401)

    def test_invalid_token_is_rejected(self):
        response = self.client.get(
            "/api/v1/models",
            headers={"Authorization": "Bearer invalid"}
        )
        self.assertEqual(response.status_code, 401)

    def test_disabled_account_is_rejected(self):
        response = self.client.get(
            "/api/v1/models",
            headers={"Authorization": "Bearer disabled"}
        )
        self.assertEqual(response.status_code, 403)

    def test_uid_comes_from_verified_token(self):
        response = self.client.post(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-a"},
            json={
                "name": "ModelA",
                "layer_sizes": [2, 4, 1],
                "uid": "user-b"
            }
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.service.calls[-1][1], "user-a")

    def test_users_receive_separate_identities(self):
        self.client.get(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-a"}
        )
        self.client.get(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-b"}
        )

        self.assertEqual(
            self.service.calls,
            [("list", "user-a"), ("list", "user-b")]
        )

    def test_user_scopes_contain_no_admin_scope(self):
        self.client.get(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-a"}
        )

        grants = self.permissions._grants["user-a"]

        self.assertEqual(set(grants), set(USER_SCOPES))
        self.assertFalse(any("admin" in scope.lower() for scope in grants))

    def test_invalid_model_name_is_rejected(self):
        response = self.client.post(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-a"},
            json={
                "name": "../outside",
                "layer_sizes": [2, 1]
            }
        )
        self.assertEqual(response.status_code, 400)

    def test_invalid_architecture_is_rejected(self):
        response = self.client.post(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-a"},
            json={
                "name": "BadModel",
                "layer_sizes": [2, 0, 1]
            }
        )
        self.assertEqual(response.status_code, 400)

    def test_boolean_layer_size_is_rejected(self):
        response = self.client.post(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-a"},
            json={
                "name": "BadModel",
                "layer_sizes": [2, True, 1]
            }
        )
        self.assertEqual(response.status_code, 400)

    def test_invalid_prediction_input_is_rejected(self):
        response = self.client.post(
            "/api/v1/models/ModelA/predict",
            headers={"Authorization": "Bearer user-a"},
            json={"inputs": [1, float("inf")]}
        )
        self.assertEqual(response.status_code, 400)

    def test_prediction_requires_authentication(self):
        response = self.client.post(
            "/api/v1/models/ModelA/predict",
            json={"inputs": [1, 2]}
        )
        self.assertEqual(response.status_code, 401)

    def test_admin_routes_are_not_exposed(self):
        for path in (
            "/api/v1/admin",
            "/api/v1/admin/keys",
            "/api/v1/admin/permissions"
        ):
            response = self.client.get(path)
            self.assertEqual(response.status_code, 404)

    def test_existing_permissions_are_not_overwritten(self):
        self.permissions.grant("user-a", ["model:list"])
        self.client.get(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-a"}
        )
        self.assertTrue(self.permissions.require("user-a", "model:list"))
        with self.assertRaises(AlphaPermissionError):
            self.permissions.require("user-a", "model:delete")

    def test_oversized_architecture_is_rejected(self):
        response = self.client.post(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-a"},
            json={
                "name": "HugeModel",
                "layer_sizes": [4096] * 32
            }
        )
        self.assertEqual(response.status_code, 400)

    def test_request_body_limit_is_enforced(self):
        response = self.client.post(
            "/api/v1/models",
            headers={
                "Authorization": "Bearer user-a",
                "Content-Type": "application/json"
            },
            data=" " * (1024 * 1024 + 100)
        )
        self.assertEqual(response.status_code, 413)

    def test_permissions_survive_restart(self):
        path = self.temp.name + "/persistent.json"

        first = PermissionManager(path)
        first.grant("user-a", ["model:list"])

        second = PermissionManager(path)
        self.assertTrue(second.require("user-a", "model:list"))

    def test_train_endpoint_validates_and_uses_verified_uid(self):
        response = self.client.post(
            "/api/v1/models/M1/train",
            headers={"Authorization": "Bearer user-a"},
            json={"dataset": [[[0.0, 1.0], [1.0]], [[1.0, 0.0], [0.0]]],
                  "epochs": 3, "optimizer": {"type": "sgd", "learning_rate": 0.01},
                  "uid": "user-b"}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.service.calls[-1][1], "user-a")
        self.assertEqual(self.service.calls[-1][4], 3)

    def test_train_endpoint_rejects_unsafe_options(self):
        response = self.client.post(
            "/api/v1/models/M1/train",
            headers={"Authorization": "Bearer user-a"},
            json={"dataset": [[[0.0], [1.0]]], "epochs": 1001,
                  "optimizer": {"type": "python", "path": "/etc/passwd"}}
        )
        self.assertEqual(response.status_code, 400)

    def test_evaluate_endpoint_validates_dataset(self):
        response = self.client.post(
            "/api/v1/models/M1/evaluate",
            headers={"Authorization": "Bearer user-a"},
            json={"dataset": [[[0.0, 1.0], [1.0]]]}
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn("evaluation", response.json)

    def test_evaluate_endpoint_rejects_non_finite_values(self):
        response = self.client.post(
            "/api/v1/models/M1/evaluate",
            headers={"Authorization": "Bearer user-a"},
            json={"dataset": [[[float("nan")], [1.0]]]}
        )
        self.assertEqual(response.status_code, 400)

    def test_revoking_all_permissions_is_not_undone_by_next_login(self):
        self.permissions.ensure_grant("user-a", USER_SCOPES)
        self.permissions.revoke("user-a")
        response = self.client.get(
            "/api/v1/models",
            headers={"Authorization": "Bearer user-a"}
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(self.permissions._grants["user-a"], [])


if __name__ == "__main__":
    unittest.main()
