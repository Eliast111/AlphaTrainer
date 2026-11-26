import json
import unittest
from unittest.mock import patch

from cloud.alpha_api import AlphaCloudAPI


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")
    def __enter__(self):
        return self
    def __exit__(self, *_):
        return False
    def read(self, limit=-1):
        return self.payload[:limit]


class AlphaCloudAPIJobsTests(unittest.TestCase):
    def setUp(self):
        self.api = AlphaCloudAPI("https://cloud.example", lambda: "test-token")

    @patch("cloud.alpha_api.urlopen")
    def test_submit_training_job_uses_async_endpoint(self, mocked):
        mocked.return_value = FakeResponse({"job": {"id": "a" * 32, "status": "queued"}})
        result = self.api.submit_train_job(
            "model one", [[[0, 0], [0]]], epochs=3,
            optimizer={"type": "sgd", "learning_rate": 0.01}, batch_size=1
        )
        self.assertEqual(result["job"]["status"], "queued")
        request = mocked.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/api/v1/models/model%20one/train-jobs"))
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["epochs"], 3)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-token")

    @patch("cloud.alpha_api.urlopen")
    def test_list_jobs_returns_only_jobs_array(self, mocked):
        mocked.return_value = FakeResponse({"jobs": [{"id": "b" * 32}]})
        self.assertEqual(self.api.list_jobs(), [{"id": "b" * 32}])
        self.assertTrue(mocked.call_args.args[0].full_url.endswith("/api/v1/jobs"))

    @patch("cloud.alpha_api.urlopen")
    def test_get_and_cancel_job_use_job_endpoint(self, mocked):
        job_id = "c" * 32
        mocked.return_value = FakeResponse({"job": {"id": job_id, "status": "queued"}})
        self.assertEqual(self.api.get_job(job_id)["id"], job_id)
        self.assertTrue(mocked.call_args.args[0].full_url.endswith("/api/v1/jobs/" + job_id))
        mocked.return_value = FakeResponse({"cancelled": True})
        self.assertTrue(self.api.cancel_job(job_id)["cancelled"])
        self.assertEqual(mocked.call_args.args[0].get_method(), "DELETE")


if __name__ == "__main__":
    unittest.main()
