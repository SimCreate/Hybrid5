"""
OpenAI-compatible HTTP API server for the 5-node Hybrid DeepSeek-V4.1-Flash-1214 (763B) cluster:
  - RTX 5090 (Coordinator: Attn + KV + Shared + Head + Local DSpark 14B Speculative Drafter)
  - 4x DGX Spark (Workers: Routed Experts + NVMe Engram over 5-node ConnectX RoCEv2 tree)

Endpoints:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions  (supports stream=true SSE and stream=false, plus extra options:
                              spec=true|false, thresh=0.25, max_drafts=5, enable_thinking=false)
"""

if __name__ == "__main__":
    raise SystemExit("Use python3 api/authenticated_api.py")

from api1214.protocol import Completion, prompt
from api1214 import vision_bridge as vision
import asyncio
import json
import os
import secrets
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from pydantic_core import to_json
from tokenizers import Tokenizer


WEIGHTS_DIR = os.environ.get(
    "HYBRID5_WEIGHTS_DIR",
    "./weights",
)
DAEMON_HOST = os.environ.get("HYBRID5_DAEMON_HOST", "127.0.0.1")
DAEMON_PORT = int(os.environ.get("HYBRID5_DAEMON_PORT", "19500"))
API_HOST = os.environ.get("HYBRID5_API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("HYBRID5_API_PORT", "8080"))
MODEL_ID = "deepseek-v4.1-flash-1214"

CONTEXT_WINDOW = 1 << 20
BOS_ID = 0
EOS_ID = 1
USER_ID = 128803
ASST_ID = 128804
END_THINK_ID = 128822

tok = Tokenizer.from_file(os.path.join(WEIGHTS_DIR, "tokenizer.json"))
engine_slots = asyncio.Semaphore(32)

app = FastAPI(title="Hybrid5 DeepSeek-V4.1-Flash-1214 API", version="1.1.0")


class ChatMessage(BaseModel):
    role: str
    content: Any = None
    tool_calls: Optional[List[dict]] = None
    tool_call_id: Optional[str] = None
    reasoning_content: Optional[str] = None
    reasoning: Optional[str] = None


class ChatCompletionReq(BaseModel):
    model: str = MODEL_ID
    messages: List[ChatMessage] = Field(min_length=1)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    tools: Optional[List[dict]] = None
    tool_choice: Any = None
    parallel_tool_calls: bool = True
    reasoning_effort: Any = None
    reasoning: Optional[dict] = None
    chat_template_kwargs: Optional[dict] = None
    thinking: Any = None
    temperature: float = Field(default=0.0, ge=0, le=100, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    seed: Optional[int] = Field(default=None, ge=-(1<<63), lt=1<<64)
    stream: bool = False
    spec: bool = True
    copy_spec: bool = True
    thresh: float = 0.32
    max_drafts: int = Field(default=7, ge=0, le=7)
    enable_thinking: Optional[bool] = None
    prediction: Optional[Any] = None


def extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(content)


def build_prompt_ids(messages: List[ChatMessage], enable_thinking: bool) -> List[int]:
    return prompt(ChatCompletionReq(messages=messages,enable_thinking=enable_thinking),tok)[0]


async def query_daemon(payload: Dict[str, Any]) -> AsyncIterator[Dict[str, Any]]:
    reader, writer = await asyncio.open_connection(DAEMON_HOST, DAEMON_PORT)
    try:
        rows = payload.pop("_image_rows", ())
        writer.write(to_json(payload) + b"\n")
        await writer.drain()
        for block in rows:
            writer.write(block)
            await writer.drain()
        while True:
            raw = await reader.readline()
            if not raw:
                break
            yield json.loads(raw.decode("utf-8"))
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


@app.get("/health")
async def health():
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(DAEMON_HOST, DAEMON_PORT), timeout=2.0
        )
        writer.close()
        await writer.wait_closed()
        return {"status": "ok", "vision_configured": bool(os.getenv("HYBRID5_VISION_COMMAND")), "model": MODEL_ID, "context_window": CONTEXT_WINDOW, "daemon": f"{DAEMON_HOST}:{DAEMON_PORT}"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"daemon unavailable: {e}")


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 1766400000,
                "owned_by": "hybrid5-5090-4xspark",
                "max_model_len": CONTEXT_WINDOW,
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionReq):
    if req.temperature>0 and (req.temperature<1e-5 or req.top_p!=1.0):
        raise HTTPException(400,"Sampling requires temperature >= 0.00001 and top_p=1")
    try:
        images = []
        prompt_ids, mode, effort, names = prompt(req,tok,images)
        if images:
            prompt_ids, spans, rows = await vision.expand(prompt_ids, images, CONTEXT_WINDOW-9)
    except vision.ImageError as exc:
        raise HTTPException(400, str(exc)) from exc
    except vision.Unavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except (ValueError,TypeError,KeyError,AttributeError,AssertionError,NotImplementedError) as exc:
        raise HTTPException(400,"Invalid chat history, tool schema or reasoning settings") from exc
    room=CONTEXT_WINDOW-len(prompt_ids)-8
    if room<1:
        raise HTTPException(400,f"Prompt exceeds the engine context window of {CONTEXT_WINDOW} tokens (8 reserved)")
    limit=min(room,req.max_completion_tokens or req.max_tokens or (8192 if effort or names else 512))
    prediction_ids: List[int] = []
    if req.prediction is not None:
        pred_text = ""
        if isinstance(req.prediction, dict):
            pred_text = extract_text(req.prediction.get("content", ""))
        elif isinstance(req.prediction, str):
            pred_text = req.prediction
        if pred_text:
            prediction_ids = tok.encode(pred_text, add_special_tokens=False).ids
    payload = {
        "prompt_ids": prompt_ids,
        "prediction_ids": prediction_ids,
        "max_tokens": limit,
        "spec": req.spec,
        "copy_spec": req.copy_spec,
        "thresh": req.thresh,
        "max_drafts": req.max_drafts,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "seed": req.seed if req.seed is not None else secrets.randbits(64),
    }
    if images:
        # A text-only daemon must reject these requests rather than generating
        # from the placeholder IDs if the two components are upgraded separately.
        payload["vision_prompt_ids"] = payload.pop("prompt_ids")
        payload["image_spans"] = spans
        payload["_image_rows"] = rows
    comp_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())

    base = dict(id=comp_id,created=created,model=req.model)

    async def events():
        decoder=Completion(tok,mode,names)
        async with engine_slots:
            async for msg in query_daemon(payload):
                if "error" in msg:
                    raise ValueError("Engine rejected request")
                if "token" in msg:
                    delta=decoder.feed(msg["token"])
                    if delta:
                        yield delta,None,{}
                elif msg.get("done"):
                    last,reason=decoder.finish()
                    if last:
                        yield last,None,{}
                    count=msg["gen_tokens"]
                    usage=dict(prompt_tokens=len(prompt_ids),completion_tokens=count,
                               total_tokens=len(prompt_ids)+count,
                               prompt_tokens_details=dict(cached_tokens=msg.get("cached_tokens",0)),
                               completion_tokens_details=dict(reasoning_tokens=decoder.reason_tokens))
                    msg.update(reasoning_effort=effort,thinking_mode=mode,tool_count=len(names))
                    if images:
                        msg.update(image_count=len(images), image_tokens=sum(spans[1::2]))
                    yield {},reason,dict(usage=usage,hybrid5_stats=msg)
                    return
            raise ValueError("Engine disconnected before completion")

    errors=(ValueError,TypeError,AssertionError,KeyError,OSError)
    error="Invalid or incomplete model response. No partial tool calls were returned."
    if req.stream:
        async def sse_gen():
            def chunk(delta,reason=None,extra=None):
                obj=dict(**base,object="chat.completion.chunk",
                         choices=[dict(index=0,delta=delta,finish_reason=reason)],**(extra or {}))
                return "data: "+json.dumps(obj,ensure_ascii=False)+"\n\n"
            yield chunk(dict(role="assistant"))
            try:
                async for delta,reason,extra in events():
                    yield chunk(delta,reason,extra)
            except errors:
                yield 'data: '+json.dumps({"error":{"message":error,"type":"server_error"}})+'\n\n'
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse_gen(),media_type="text/event-stream")

    message={"role":"assistant","content":""}
    try:
        async for delta,reason,extra in events():
            for key,value in delta.items():
                if key=="tool_calls":
                    for call in value:
                        call.pop("index",None)
                    message[key]=value
                else:
                    message[key]=message.get(key,"")+value
    except errors as exc:
        raise HTTPException(502,error) from exc
    if message.get("tool_calls") and not message["content"]:
        message["content"]=None
    return JSONResponse(dict(**base,object="chat.completion",
                        choices=[dict(index=0,message=message,finish_reason=reason)],**extra))
