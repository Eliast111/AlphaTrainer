import unittest

from models.plugins import PluginRegistry
from plugins import PluginManager


class TestPluginRegistry(unittest.TestCase):
    def setUp(self):
        self.registry = PluginRegistry()

    def test_legacy_registration_remains_compatible(self):
        self.registry.register("simple", lambda value: value + 1)
        self.assertEqual(self.registry.create("simple", value=4), 5)

    def test_register_validates_semver(self):
        with self.assertRaises(ValueError):
            self.registry.register("bad-version", lambda: None, version="latest")

    def test_register_rejects_duplicate_permissions(self):
        with self.assertRaises(ValueError):
            self.registry.register("p", lambda: None, permissions=["read", "read"])

    def test_permission_required_before_activation(self):
        with self.assertRaises(PermissionError):
            self.registry.register("p", lambda: "ok", permissions=["network"], enabled=True)

    def test_disabled_plugin_cannot_be_created(self):
        self.registry.register("p", lambda: "ok", enabled=False)
        with self.assertRaises(RuntimeError):
            self.registry.create("p")

    def test_permissions_are_checked_at_creation(self):
        self.registry.register(
            "p", lambda: "ok", permissions=["read"], enabled=False
        )
        self.registry.enable("p", granted_permissions=["read"])
        self.assertEqual(self.registry.create("p"), "ok")

    def test_disable_blocks_creation(self):
        self.registry.register("p", lambda: "ok")
        self.registry.disable("p")
        with self.assertRaises(RuntimeError):
            self.registry.create("p")

    def test_info_does_not_expose_builder(self):
        self.registry.register("p", lambda: "ok")
        self.assertNotIn("builder", self.registry.info("p"))

    def test_unregister_returns_builder(self):
        builder = lambda: "ok"
        self.registry.register("p", builder)
        self.assertIs(self.registry.unregister("p"), builder)

    def test_unknown_plugin_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.registry.info("missing")


class TestPluginManager(unittest.TestCase):
    def setUp(self):
        self.manager = PluginManager()

    def test_plugins_start_disabled(self):
        self.manager.register("sample", lambda: "ready")
        with self.assertRaises(RuntimeError):
            self.manager.create("sample")

    def test_explicit_enable_activates_plugin(self):
        self.manager.register("sample", lambda value: value * 2)
        self.manager.enable("sample")
        self.assertEqual(self.manager.create("sample", value=4), 8)

    def test_required_permission_must_be_granted(self):
        self.manager.register("network-tool", lambda: True, permissions=["network"])
        with self.assertRaises(PermissionError):
            self.manager.enable("network-tool")
        self.manager.enable("network-tool", granted_permissions=["network"])
        self.assertTrue(self.manager.create("network-tool"))

    def test_disable_and_remove(self):
        self.manager.register("sample", lambda: 1)
        self.manager.enable("sample")
        self.manager.disable("sample")
        with self.assertRaises(RuntimeError):
            self.manager.create("sample")
        self.assertTrue(callable(self.manager.remove("sample")))

    def test_listing_contains_metadata_only(self):
        self.manager.register("sample", lambda: 1, version="2.1.0")
        info = self.manager.list_plugins()[0]
        self.assertEqual(info["version"], "2.1.0")
        self.assertFalse(info["enabled"])
        self.assertNotIn("builder", info)


if __name__ == "__main__":
    unittest.main()
