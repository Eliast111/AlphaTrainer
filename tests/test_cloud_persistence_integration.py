import tempfile
import unittest
from pathlib import Path

from cloud_api import USER_SCOPES, _delete_cloud_model, build_cloud_service


class CloudPersistenceIntegrationTests(unittest.TestCase):
    def test_model_and_owner_survive_cloud_service_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            service, permissions = build_cloud_service(directory)
            uid = "firebase-user-1"
            permissions.ensure_grant(uid, USER_SCOPES)
            service.create_model(
                uid, "AlphaCloudModel", [2, 4, 1],
                activation="relu", seed=42,
            )
            service.persistence_manager.save_all(
                service.core, service.cloud_datasets
            )

            restarted, _ = build_cloud_service(directory)
            self.assertEqual(
                restarted.list_models(uid), ["AlphaCloudModel"]
            )
            self.assertEqual(
                restarted.gateway.isolation.owner_of("AlphaCloudModel"), uid
            )

    def test_stale_owner_entry_is_removed_after_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            service, _ = build_cloud_service(directory)
            service.gateway.isolation.register("stale-model", "firebase-user-1")

            restarted, _ = build_cloud_service(directory)

            self.assertIsNone(
                restarted.gateway.isolation.owner_of("stale-model")
            )

    def test_delete_persists_before_removing_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            service, permissions = build_cloud_service(directory)
            uid = "firebase-delete-user"
            permissions.ensure_grant(uid, USER_SCOPES)
            service.create_model(uid, "DeleteAfterSave", [2, 3, 1], seed=7)
            service.persistence_manager.save_all(service.core, service.cloud_datasets)

            _delete_cloud_model(service, uid, "DeleteAfterSave")

            self.assertNotIn("DeleteAfterSave", service.core.list_models())
            self.assertIsNone(service.gateway.isolation.owner_of("DeleteAfterSave"))
            restarted, _ = build_cloud_service(directory)
            self.assertNotIn("DeleteAfterSave", restarted.core.list_models())

    def test_failed_delete_persistence_restores_model_and_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            service, permissions = build_cloud_service(directory)
            uid = "firebase-delete-rollback-user"
            permissions.ensure_grant(uid, USER_SCOPES)
            service.create_model(uid, "KeepOnSaveFailure", [2, 3, 1], seed=8)
            service.persistence_manager.save_all(service.core, service.cloud_datasets)
            original_manager = service.persistence_manager

            class FailingPersistence:
                def save_all(self, alpha, datasets):
                    raise OSError("simulated persistence failure")

            service.persistence_manager = FailingPersistence()
            with self.assertRaises(OSError):
                _delete_cloud_model(service, uid, "KeepOnSaveFailure")

            self.assertIn("KeepOnSaveFailure", service.core.list_models())
            self.assertEqual(
                service.gateway.isolation.owner_of("KeepOnSaveFailure"), uid
            )
            service.persistence_manager = original_manager
            restarted, _ = build_cloud_service(directory)
            self.assertEqual(
                restarted.list_models(uid), ["KeepOnSaveFailure"]
            )

    def test_reconciliation_does_not_assign_owner_to_unowned_model(self):
        with tempfile.TemporaryDirectory() as directory:
            service, _ = build_cloud_service(directory)
            service.gateway.isolation.register("owned-model", "firebase-user-1")
            service.gateway.isolation.reconcile([])
            service.gateway.isolation.reconcile(["unowned-model"])

            self.assertIsNone(
                service.gateway.isolation.owner_of("unowned-model")
            )
            self.assertIsNone(
                service.gateway.isolation.owner_of("owned-model")
            )


if __name__ == "__main__":
    unittest.main()
