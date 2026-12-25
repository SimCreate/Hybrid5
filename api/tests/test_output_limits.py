"""Exercise the deployed ASGI entry point without sockets, real keys or GPUs."""
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import AsyncMock, patch

import httpx

API_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(API_DIR))
import api_key

TOOLS = [{"type": "function", "function": {"name": "local_time",
          "parameters": {"type": "object", "properties": {}}}}]
DEFAULTS = {"chat": 32_768, "thinking_or_tools": 65_536}


class OutputLimits(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        # The tokenizer tests import another release under the same module names.
        # Reproduce a fresh launcher process and restore the previous imports.
        cls.enterClassContext(patch.dict(sys.modules))
        cls.enterClassContext(patch.object(sys, "path", sys.path.copy()))
        for name in list(sys.modules):
            if name in ("openai_server", "api1214") or name.startswith("api1214."):
                del sys.modules[name]
        cls.enterClassContext(patch.object(api_key, "read_key", return_value=b"test-only"))
        with patch("uvicorn.run") as start:
            runpy.run_path(str(API_DIR / "authenticated_api.py"), run_name="__main__")
        start.assert_called_once()
        cls.app = start.call_args.args[0]
        cls.engine = sys.modules["openai_server"]
        assert Path(cls.engine.__file__).resolve() == API_DIR / "openai_server.py"

    async def asyncSetUp(self):
        self.sent = []

        async def daemon(payload):
            self.sent.append(payload)
            yield {"token": 1}
            yield {"done": True, "gen_tokens": 1}

        mock = patch.object(self.engine, "query_daemon", daemon)
        mock.start()
        self.addCleanup(mock.stop)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def chat(self, expected, status=200, **opts):
        before = len(self.sent)
        payload = dict(messages=[dict(role="user", content="안녕하세요")], **opts)
        response = await self.client.post("/v1/chat/completions", json=payload, headers=api_key.auth_headers())
        self.assertEqual(response.status_code, status)
        if status != 200:
            self.assertEqual(len(self.sent), before)
            return
        self.assertEqual(len(self.sent), before + 1)
        self.assertEqual(self.sent[-1]["max_tokens"], expected)
        if opts.get("stream"):
            self.assertTrue(response.text.rstrip().endswith("data: [DONE]"))
        else:
            self.assertTrue(response.json()["hybrid5_stats"]["done"])

    async def test_modes(self):
        for opts in ({}, {"prediction": {"type": "content", "content": "def example():"}},
                     {"tools": TOOLS, "tool_choice": "none"}, {"reasoning_effort": "none"},
                     {"max_tokens": None, "max_completion_tokens": None, "stream": True}):
            with self.subTest(opts=opts):
                await self.chat(32_768, **opts)
        for opts in ({"enable_thinking": True}, {"thinking": {"type": "enabled"}},
                     {"reasoning": {"effort": "high"}}, {"chat_template_kwargs": {"thinking": True}},
                     {"tools": TOOLS}, {"tools": TOOLS, "tool_choice": "required", "stream": True}):
            with self.subTest(opts=opts):
                await self.chat(65_536, **opts)

    async def test_explicit_limits(self):
        await self.chat(1, max_tokens=1)
        await self.chat(256_000, max_tokens=256_000, tools=TOOLS)
        await self.chat(64, max_completion_tokens=64, enable_thinking=True, stream=True)
        await self.chat(19, max_tokens=10, max_completion_tokens=19)
        await self.chat(None, 422, max_tokens=0)
        await self.chat(None, 400, reasoning_effort="unknown")
        await self.chat(None, 400, tool_choice="required")

    async def test_context_clamp(self):
        await self.chat(32_768)
        room = self.engine.CONTEXT_WINDOW - len(self.sent[-1]["prompt_ids"]) - 8
        await self.chat(room, max_completion_tokens=2**20)
        with patch.object(self.engine, "prompt", return_value=(range(1_048_567), "chat", None, set())):
            await self.chat(1)
        with patch.object(self.engine, "prompt", return_value=(range(1_048_568), "chat", None, set())):
            await self.chat(None, 400)

    async def test_health_and_authentication(self):
        with patch.object(self.engine, "health", AsyncMock(return_value={"status": "ok"})):
            health = await self.client.get("/health")
        self.assertEqual(health.json(), {"status": "ok", "default_output_tokens": DEFAULTS})
        self.assertEqual((await self.client.post("/v1/chat/completions", json={})).status_code, 401)
        self.assertEqual((await self.client.get("/v1/models")).status_code, 401)
        models = await self.client.get("/v1/models", headers=api_key.auth_headers())
        self.assertEqual(models.json()["data"][0]["max_model_len"], 1_048_576)
        self.assertEqual(self.sent, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
