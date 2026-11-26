import base64
import json
import os
import unittest
from unittest.mock import patch, MagicMock
from urllib.error import HTTPError

from cloud_api import _firebase_verifier


def make_token(auth_time=100):
    header = base64.urlsafe_b64encode(b'{"alg":"RS256"}').decode().rstrip("=")
    payload = base64.urlsafe_b64encode(
        json.dumps({"auth_time": auth_time}).encode()
    ).decode().rstrip("=")
    return header + "." + payload + ".signature"


class FirebaseRESTVerifierTests(unittest.TestCase):

    def setUp(self):
        self.env = patch.dict(
            os.environ,
            {"ALPHATRAINER_FIREBASE_API_KEY": "test-api-key"}
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    @patch("urllib.request.urlopen")
    def test_valid_token_returns_uid(self, urlopen):
        response = MagicMock()
        response.read.return_value = json.dumps({
            "users": [{
                "localId": "user-123",
                "disabled": False,
                "validSince": "50"
            }]
        }).encode()
        urlopen.return_value.__enter__.return_value = response

        result = _firebase_verifier()(make_token(100))

        self.assertEqual(result["uid"], "user-123")
        self.assertFalse(result["disabled"])

    @patch("urllib.request.urlopen")
    def test_disabled_account_is_returned_as_disabled(self, urlopen):
        response = MagicMock()
        response.read.return_value = json.dumps({
            "users": [{
                "localId": "user-123",
                "disabled": True
            }]
        }).encode()
        urlopen.return_value.__enter__.return_value = response

        result = _firebase_verifier()(make_token())

        self.assertTrue(result["disabled"])

    @patch("urllib.request.urlopen")
    def test_revoked_token_is_rejected(self, urlopen):
        response = MagicMock()
        response.read.return_value = json.dumps({
            "users": [{
                "localId": "user-123",
                "disabled": False,
                "validSince": "150"
            }]
        }).encode()
        urlopen.return_value.__enter__.return_value = response

        with self.assertRaises(ValueError):
            _firebase_verifier()(make_token(100))

    @patch("urllib.request.urlopen")
    def test_missing_user_is_rejected(self, urlopen):
        response = MagicMock()
        response.read.return_value = b'{"users":[]}'
        urlopen.return_value.__enter__.return_value = response

        with self.assertRaises(ValueError):
            _firebase_verifier()(make_token())

    def test_missing_api_key_is_rejected(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                _firebase_verifier()(make_token())


if __name__ == "__main__":
    unittest.main()
