import tempfile,unittest
from pathlib import Path
from security import APIKeyManager,PermissionManager,ModelIsolation,RateLimiter,AuditLog,SecurityGateway,SecureAlphaService
from security.api_keys import APIKeyError
from security.permissions import PermissionError
from core.alpha_core import AlphaCore
from amf import export_model,inspect,import_model

class Phase9CompleteTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.base=Path(self.tmp.name)
        self.keys=APIKeyManager(self.base/"keys.json",pepper="x"*48)
        self.perms=PermissionManager(self.base/"perms.json")
        self.iso=ModelIsolation(self.base/"owners.json")
        self.audit=AuditLog(self.base/"audit.jsonl")
        self.gateway=SecurityGateway(self.keys,self.perms,RateLimiter(100),self.audit,self.iso)
        self.core=AlphaCore(); self.service=SecureAlphaService(self.core,self.gateway)
    def tearDown(self): self.tmp.cleanup()
    def key(self,owner,scopes):
        self.perms.grant(owner,scopes); return self.keys.create(owner,scopes)["api_key"]
    def test_secret_not_stored_plaintext_and_revoke(self):
        created=self.keys.create("alice",["model:create"]); raw=(self.base/"keys.json").read_text()
        self.assertNotIn(created["api_key"],raw); self.keys.revoke(created["key_id"],"alice")
        with self.assertRaises(APIKeyError): self.keys.validate(created["api_key"])
    def test_deny_by_default(self):
        key=self.keys.create("alice",["model:create"])["api_key"]
        with self.assertRaises(PermissionError): self.gateway.authorize(key,"model:create")
    def test_create_and_owner_filtered_list(self):
        key=self.key("alice",["model:create","model:list"])
        self.service.create_model(key,"m1",[2,1])
        self.assertEqual(self.service.list_models(key),["m1"])
        other=self.key("bob",["model:list"])
        self.assertEqual(self.service.list_models(other),[])
    def test_cross_owner_access_denied(self):
        a=self.key("alice",["model:create","model:read"]); self.service.create_model(a,"m1",[2,1])
        b=self.key("bob",["model:read"])
        with self.assertRaises(PermissionError): self.service.get_model(b,"m1")
    def test_predict_requires_scope(self):
        a=self.key("alice",["model:create"]); self.service.create_model(a,"m1",[2,1])
        with self.assertRaises(Exception): self.service.predict(a,"m1",[1,2])
    def test_audit_chain_verifies_after_restart(self):
        self.audit.record("a","test"); self.assertTrue(AuditLog(self.base/"audit.jsonl").verify())
    def test_audit_detects_tampering(self):
        self.audit.record("a","test"); p=self.base/"audit.jsonl"; p.write_text(p.read_text().replace('"test"','"changed"'))
        from security.audit import AuditLogError
        with self.assertRaises(AuditLogError): AuditLog(p)
    def test_amf_export_inspect_import(self):
        key=self.key("alice",["model:create","model:export"]); self.service.create_model(key,"m1",[2,1])
        path=self.base/"m1.amf"; self.service.export_amf(key,"m1",path)
        manifest,payload=inspect(path); self.assertEqual(manifest["name"],"m1"); self.assertTrue(payload)
        clone=AlphaCore(); import_model(clone,"m2",path); self.assertIn("m2",clone.list_models())
    def test_amf_tampering_rejected(self):
        key=self.key("alice",["model:create","model:export"]); self.service.create_model(key,"m1",[2,1])
        path=self.base/"m1.amf"; export_model(self.core,"m1",path)
        import zipfile
        bad=self.base/"bad.amf"
        with zipfile.ZipFile(path) as src,zipfile.ZipFile(bad,"w") as dst:
            for n in src.namelist(): dst.writestr(n,b"{}" if n=="model.json" else src.read(n))
        with self.assertRaises(ValueError): inspect(bad)
    def test_rate_limit(self):
        from security.limits import RateLimitError
        limiter=RateLimiter(1,60); limiter.check("a")
        with self.assertRaises(RateLimitError): limiter.check("a")
    def test_remove_cleans_owner(self):
        key=self.key("alice",["model:create","model:delete"]); self.service.create_model(key,"m1",[2,1])
        self.service.remove_model(key,"m1"); self.assertIsNone(self.iso.owner_of("m1"))

    def test_permissions_refresh_between_manager_instances(self):
        self.perms.grant("alice", ["model:read"])
        other = PermissionManager(self.base / "perms.json")
        other.revoke("alice", "model:read")
        with self.assertRaises(PermissionError):
            self.perms.require("alice", "model:read")

    def test_model_ownership_refresh_between_manager_instances(self):
        other = ModelIsolation(self.base / "owners.json")
        other.register("shared-model", "alice")
        self.assertEqual(self.iso.owner_of("shared-model"), "alice")

    def test_sqlite_rate_limit_is_shared_between_instances(self):
        from security.limits import RateLimitError
        path = self.base / "rate.sqlite3"
        first = RateLimiter(1, 60, storage_path=path)
        second = RateLimiter(1, 60, storage_path=path)
        first.check("alice")
        with self.assertRaises(RateLimitError):
            second.check("alice")

    def test_audit_chain_appends_across_instances(self):
        first = AuditLog(self.base / "shared-audit.jsonl")
        second = AuditLog(self.base / "shared-audit.jsonl")
        first.record("alice", "one")
        second.record("bob", "two")
        self.assertTrue(first.verify())
        self.assertEqual(len(first.events()), 2)

    def test_cloud_dataset_validator_rejects_non_finite_and_oversized_values(self):
        from cloud_api import _valid_dataset
        self.assertTrue(_valid_dataset([[[0.0, 1.0], [1.0]]]))
        self.assertFalse(_valid_dataset([[[float("nan")], [1.0]]]))
        self.assertFalse(_valid_dataset([[[10 ** 10000], [1.0]]]))

    def test_cloud_amf_validator_rejects_compressed_bomb_size(self):
        import zipfile
        from cloud_api import _validate_cloud_amf
        path = self.base / "oversized.amf"
        manifest = b'{"format":"alpha_model_format_v1","version":1}'
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", manifest)
            archive.writestr("model.json", b"0" * (1024 * 1024 + 10))
        with self.assertRaises(ValueError):
            _validate_cloud_amf(path)

if __name__=="__main__": unittest.main()
