import tempfile
import time
import unittest
from pathlib import Path

from cloud.jobs import CloudJobManager, CloudJobError


class CloudJobManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.calls = []
        def runner(job):
            self.calls.append(job)
            if job["payload"].get("fail"):
                raise RuntimeError("internal secret")
            return {"loss": 0.25, "epochs": job["payload"].get("epochs", 1)}
        self.manager = CloudJobManager(Path(self.tmp.name) / "jobs.sqlite3", runner,
                                       poll_interval=0.01, autostart=False,
                                       max_jobs=3, max_jobs_per_user=2)

    def tearDown(self):
        self.manager.close()
        self.tmp.cleanup()

    def wait(self, owner, job_id, expected):
        deadline = time.time() + 2
        while time.time() < deadline:
            job = self.manager.get(owner, job_id)
            if job["status"] == expected:
                return job
            time.sleep(0.01)
        self.fail("A tarefa não chegou ao estado " + expected)

    def test_submit_run_and_persist_result(self):
        job = self.manager.submit("alice", "model-a", {"epochs": 3})
        self.assertEqual(job["status"], "queued")
        self.manager.start()
        done = self.wait("alice", job["id"], "completed")
        self.assertEqual(done["result"], {"loss": 0.25, "epochs": 3})
        self.assertEqual(len(self.manager.list("alice")), 1)

    def test_owner_isolation(self):
        job = self.manager.submit("alice", "model-a", {})
        self.assertIsNone(self.manager.get("bob", job["id"]))
        self.assertEqual(self.manager.list("bob"), [])

    def test_cancel_queued_job(self):
        job = self.manager.submit("alice", "model-a", {})
        self.assertTrue(self.manager.cancel("alice", job["id"]))
        self.assertEqual(self.manager.get("alice", job["id"])["status"], "cancelled")

    def test_active_job_limits(self):
        self.manager.submit("alice", "one", {})
        self.manager.submit("alice", "two", {})
        with self.assertRaises(CloudJobError):
            self.manager.submit("alice", "three", {})

    def test_progress_is_persisted_and_completed_at_100_percent(self):
        def runner(job, report):
            report(1, 4, {"loss": 0.5})
            return {"loss": 0.1}
        manager = CloudJobManager(Path(self.tmp.name) / "progress.sqlite3", runner,
                                  poll_interval=0.01, autostart=False)
        try:
            job = manager.submit("alice", "model-a", {})
            manager.start()
            done = self.wait_with(manager, "alice", job["id"], "completed")
            self.assertEqual(done["progress"], 100.0)
            self.assertEqual(done["current_step"], 1)
            self.assertEqual(done["total_steps"], 4)
        finally:
            manager.close()

    def test_running_job_can_be_cancelled_cooperatively(self):
        entered = __import__("threading").Event()
        def runner(job, report):
            entered.set()
            while not report(1, 5, None):
                time.sleep(0.01)
            return {"_alpha_cancelled": True, "partial": True}
        manager = CloudJobManager(Path(self.tmp.name) / "cancel-running.sqlite3", runner,
                                  poll_interval=0.01, autostart=False)
        try:
            job = manager.submit("alice", "model-a", {})
            manager.start()
            self.assertTrue(entered.wait(1))
            self.assertEqual(manager.cancel("alice", job["id"]), "requested")
            done = self.wait_with(manager, "alice", job["id"], "cancelled")
            self.assertTrue(done["result"]["partial"])
        finally:
            manager.close()


    def test_startup_worker_processes_jobs_left_queued(self):
        database = Path(self.tmp.name) / "restart.sqlite3"
        first = CloudJobManager(database, lambda job: {"recovered": True},
                                poll_interval=0.01, autostart=False)
        queued = first.submit("alice", "model-a", {})
        first.close()

        second = CloudJobManager(database, lambda job: {"recovered": True},
                                 poll_interval=0.01, autostart=True)
        try:
            done = self.wait_with(second, "alice", queued["id"], "completed")
            self.assertEqual(done["result"], {"recovered": True})
        finally:
            second.close()

    def test_startup_marks_interrupted_running_job_failed(self):
        database = Path(self.tmp.name) / "interrupted.sqlite3"
        manager = CloudJobManager(database, lambda job: {}, autostart=False)
        queued = manager.submit("alice", "model-a", {})
        with manager._db() as db:
            now = time.time()
            db.execute("UPDATE cloud_jobs SET status='running', started_at=?, heartbeat_at=? WHERE id=?",
                       (now, now, queued["id"]))
        manager.close()

        restarted = CloudJobManager(database, lambda job: {}, autostart=False)
        try:
            failed = restarted.get("alice", queued["id"])
            self.assertEqual(failed["status"], "failed")
            self.assertIn("Worker interrompido", failed["error"])
        finally:
            restarted.close()

    def test_close_requests_cooperative_cancellation(self):
        entered = __import__("threading").Event()
        def runner(job, report):
            entered.set()
            while not report(1, 5, None):
                time.sleep(0.01)
            return {"_alpha_cancelled": True}

        manager = CloudJobManager(Path(self.tmp.name) / "close-cancel.sqlite3", runner,
                                  poll_interval=0.01, autostart=False)
        job = manager.submit("alice", "model-a", {})
        manager.start()
        self.assertTrue(entered.wait(1))
        self.assertTrue(manager.close(timeout=1))
        self.assertEqual(manager.get("alice", job["id"])["status"], "cancelled")

    @staticmethod
    def wait_with(manager, owner, job_id, expected):
        deadline = time.time() + 2
        while time.time() < deadline:
            job = manager.get(owner, job_id)
            if job["status"] == expected:
                return job
            time.sleep(0.01)
        raise AssertionError("A tarefa não chegou ao estado " + expected)

    def test_failure_does_not_expose_exception(self):
        job = self.manager.submit("alice", "model-a", {"fail": True})
        self.manager.start()
        failed = self.wait("alice", job["id"], "failed")
        self.assertNotIn("secret", failed["error"])


if __name__ == "__main__":
    unittest.main()
