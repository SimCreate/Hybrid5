"""Run with the release tokenizer. No GPU, credentials or network."""
import asyncio
import base64
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api1214 import vision_bridge as vision
from api1214.protocol import prompt
import openai_server as engine

def image(raw):
    return {"type":"image_url", "image_url":{"url":"data:image/png;base64,"+base64.b64encode(raw).decode()}}


class Vision(unittest.IsolatedAsyncioTestCase):
    def render(self, messages, **kwargs):
        records = []
        tokens, _, _, _ = prompt(engine.ChatCompletionReq(messages=messages, **kwargs), engine.tok, records)
        return tokens, records

    async def test_harness_history(self):
        messages = [
            dict(role="user", content="Read this screenshot"),
            dict(role="assistant", reasoning_content="Inspect it", tool_calls=[
                dict(id="call_1", type="function", function=dict(name="read_image",arguments="{}"))]),
            dict(role="tool", tool_call_id="call_1", content="Image attached"),
            dict(role="user", content=[dict(type="text",text="Attached image(s) from tool result:"), image(b"a")]),
            dict(role="user", content="Please retry"),
        ]
        tools = [dict(type="function", function=dict(name="read_image",parameters=dict(type="object",properties={})))]
        tokens, records = self.render(messages, tools=tools, reasoning_effort="max")
        self.assertEqual(tokens.count(vision.IMAGE), 1)
        self.assertEqual([vision.inline_data(r) for r in records], [b"a"])
        encoded = b"X" * (vision.ROW * 184)
        payloads = []
        async def daemon(payload):
            payloads.append(payload)
            yield {"token":1}
            yield {"done":True,"gen_tokens":1}
        with patch.object(vision.encoder, "encode", return_value=encoded), patch.object(engine,"query_daemon",daemon):
            res = await engine.chat_completions(engine.ChatCompletionReq(messages=messages, tools=tools, reasoning_effort="max"))
        self.assertEqual(res.status_code, 200)
        data, = payloads
        self.assertNotIn("prompt_ids",data)
        self.assertEqual(data["image_spans"], [tokens.index(vision.IMAGE),184])
        self.assertEqual(len(data["vision_prompt_ids"]),len(tokens)+183)
        self.assertEqual(data["_image_rows"],[encoded])

    async def test_tool_order_and_limits(self):
        calls = [dict(id=k,type="function",function=dict(name="read_image",arguments="{}")) for k in ("a","b")]
        tokens, records = self.render([
            dict(role="user", content="Read"),
            dict(role="assistant", tool_calls=calls),
            dict(role="tool", tool_call_id="b", content=[image(b"b")]),
            dict(role="tool", tool_call_id="a", content=[image(b"a")]),
            dict(role="user", content=[image(b"c"),dict(type="input_text",text="Go")])])
        self.assertEqual([vision.inline_data(r) for r in records], [b"a",b"b",b"c"])
        class Fake:
            async def encode(self,raw):
                return raw * (4 * vision.ROW)
        ids, layout, blobs = await vision.expand(tokens,records,len(tokens)+9,Fake())
        self.assertEqual(len(ids),len(tokens)+9)
        self.assertEqual(layout[1::2],[4]*3)
        self.assertEqual([b[0] for b in blobs],list(b"abc"))
        with self.assertRaises(vision.ImageError):
            await vision.expand(tokens,records,len(tokens)+8,Fake())
        with self.assertRaises(vision.ImageError):
            await vision.expand(tokens,records[:2],999,Fake())

    def test_source_and_role_restrictions(self):
        for url in ("file:///tmp/test", "https://example.org/x", "/tmp/foo", "data:image/png;base64,!"):
            with self.assertRaises(vision.ImageError):
                vision.inline_data({"url":url})
        for role in ("system","assistant"):
            with self.assertRaises(vision.ImageError):
                self.render([dict(role=role,content=[image(b"bad")])])
        with self.assertRaises(ValueError):
            self.render([dict(role="user",content="<｜deepseek_image｜>")])

    async def test_encoder_frame_and_cache(self):
        worker = vision.Encoder()
        argv = [sys.executable,"-u","-c", """
import struct,sys
i=sys.stdin.buffer
while h:=i.read(4):
    d=i.read(struct.unpack('<I',h)[0])
    sys.stdout.buffer.write(struct.pack('<I',4)+d[:1]*(4*10240))
"""]
        import json
        with patch.dict("os.environ", HYBRID5_VISION_COMMAND=json.dumps(argv)):
            try:
                a,b,c = await asyncio.gather(*(worker.encode(x) for x in (b"a",b"b",b"a")))
                self.assertIs(a,c)
                self.assertNotEqual(a,b)
                self.assertEqual(worker.size,8*vision.ROW)
            finally:
                await worker.close()
