"""Offline ASGI checks with temporary credentials. No GPU or listener required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api_key
from authenticated_api import AuthenticatedAPI


class LocalKey(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.key = Path(temp.name) / "api-key"
        self.key.write_bytes(b"unit-test-key\n")
        self.key.chmod(0o600)
        mock = patch.object(api_key, "KEY_FILE", self.key)
        mock.start()
        self.addCleanup(mock.stop)
        self.app = AuthenticatedAPI(self.backend)

    async def backend(self, scope, receive, send):
        self.assertFalse(any(k.lower() in (b"authorization", b"x-api-key") for k, v in scope["headers"]))
        self.assertIn((b"accept", b"application/json"), scope["headers"])
        await send({"type": "http.response.start", "status": 200})

    async def request(self, path="/v1/models", method="GET", credentials=()):
        out = []
        async def receive():
            self.fail("Authentication must precede reading the request body")
        async def send(message):
            out.append(message)
        headers = [(b"accept", b"application/json"), *credentials]
        await self.app(dict(type="http", path=path, method=method, headers=headers), receive, send)
        status = out[0]["status"]
        if status != 200:
            self.assertEqual(len(out), 2)
            body = out[1]["body"]
            self.assertNotIn(b"unit-test-key", body)
            self.assertNotIn(b"wrong", body)
            code = json.loads(body)["error"]["code"]
            if status == 401:
                self.assertEqual(dict(out[0]["headers"])[b"www-authenticate"], b"Bearer")
                self.assertEqual(code, "invalid_api_key")
            else:
                self.assertEqual(code, "auth_unavailable")
        return status

    async def test_only_get_health_is_public(self):
        self.assertEqual(await self.request("/health"), 200)
        for path, method in (("/health", "POST"), ("/health/", "GET"), ("/v1/models", "GET"),
                             ("/v1/chat/completions", "POST"), ("/docs", "GET"), ("/openapi.json", "GET")):
            with self.subTest(path=path, method=method):
                self.assertEqual(await self.request(path, method), 401)

    async def test_invalid_or_ambiguous_headers(self):
        good = (b"authorization", b"Bearer unit-test-key")
        wrong = (b"Authorization", b"Bearer wrong")
        for headers in ([wrong], [good, wrong], [good, good], [(b"x-api-key", b"unit-test-key")],
                        [(b"authorization", b"Basic unit-test-key")], [(b"authorization", b"Bearer ")]):
            self.assertEqual(await self.request("/v1/chat/completions", "POST", headers), 401)

    async def test_header_stripping_and_rotation(self):
        self.assertEqual(api_key.auth_headers(), {"Authorization": "Bearer unit-test-key"})
        first = [(b"Authorization", b"bearer unit-test-key"), (b"x-api-key", b"ignore")]
        self.assertEqual(await self.request(credentials=first), 200)
        self.key.write_bytes(b"replacement")
        self.key.chmod(0o400)
        self.assertEqual(await self.request(credentials=first), 401)
        second = [(b"authorization", b"Bearer replacement")]
        self.assertEqual(await self.request("/v1/chat/completions", "POST", second), 200)

    async def test_unavailable_fails_closed(self):
        self.key.chmod(0o644)
        self.assertEqual(await self.request(), 503)
        self.key.chmod(0o600)
        self.key.parent.chmod(0o755)
        self.assertEqual(await self.request(), 503)
        self.key.parent.chmod(0o700)
        self.key.unlink()
        self.assertEqual(await self.request("/health"), 503)
        with self.assertRaises(RuntimeError):
            AuthenticatedAPI(self.backend)

    def test_bad_file_or_value(self):
        for data in (b"", b"\n", b"embedded\nnewline", b"trailing ", b"x"*1025, b"\x00", b"\xff"):
            self.key.write_bytes(data)
            with self.assertRaises(RuntimeError):
                api_key.read_key()
        self.key.write_bytes(b"valid")
        target = self.key.rename(self.key.with_name("other-file"))
        self.key.symlink_to(target)
        with self.assertRaises(RuntimeError):
            api_key.read_key()


if __name__ == "__main__":
    unittest.main(verbosity=2)
