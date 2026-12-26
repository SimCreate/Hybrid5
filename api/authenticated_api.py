"""Authenticated HTTP service and generation defaults for Hybrid5."""
import json
from secrets import compare_digest
import api_key

DEFAULT_OUTPUT_TOKENS = {"chat": 32_768, "thinking_or_tools": 65_536}


def create_app(engine):
    """Keep the archived engine and its context checks intact."""
    from fastapi import FastAPI, HTTPException
    from api1214.protocol import settings

    from contextlib import asynccontextmanager
    from api1214.vision_bridge import encoder

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await encoder.close()

    app = FastAPI(title=engine.app.title, version=engine.app.version, lifespan=lifespan)
    app.get("/v1/models")(engine.list_models)

    @app.get("/health")
    async def health():
        return {**await engine.health(), "default_output_tokens": DEFAULT_OUTPUT_TOKENS}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: engine.ChatCompletionReq):
        if req.max_completion_tokens is None and req.max_tokens is None:
            try:
                mode, _ = settings(req)
            except (ValueError, TypeError, KeyError) as exc:
                raise HTTPException(400, "Invalid reasoning settings") from exc
            tools_enabled = req.tools and req.tool_choice != "none"
            kind = "thinking_or_tools" if mode == "thinking" or tools_enabled else "chat"
            req.max_tokens = DEFAULT_OUTPUT_TOKENS[kind]
        # The engine retains precedence for max_completion_tokens and reserves
        # eight tokens after counting the full rendered prompt, including tools.
        return await engine.chat_completions(req)

    return AuthenticatedAPI(app)


class AuthenticatedAPI:
    def __init__(self, app):
        api_key.read_key()  # Refuse to start without the configured credential.
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        # The local supervisor probes exactly GET /health without a bearer token.
        probe = scope["method"] == "GET" and scope["path"] == "/health"
        headers = scope.get("headers", ())
        supplied = [v for k, v in headers if k.lower() == b"authorization"]
        try:
            key = api_key.read_key()
        except RuntimeError:
            await self.reject(send, unavailable=True)
            return
        if not probe:
            scheme, sep, token = supplied[0].partition(b" ") if len(supplied) == 1 else (b"", b"", b"")
            if not sep or scheme.lower() != b"bearer" or not compare_digest(token, key):
                await self.reject(send)
                return
        # Don't expose client credentials to the request parser, logs or inference.
        clean = [(k, v) for k, v in headers if k.lower() not in (b"authorization", b"x-api-key")]
        await self.app(dict(scope, headers=clean), receive, send)

    @staticmethod
    async def reject(send, unavailable=False):
        headers = [(b"content-type", b"application/json"), (b"cache-control", b"no-store")]
        if unavailable:
            status, message, kind, code = 503, "Authentication unavailable", "server_error", "auth_unavailable"
        else:
            status, message, kind, code = 401, "Invalid or missing API key", "authentication_error", "invalid_api_key"
            headers.append((b"www-authenticate", b"Bearer"))
        body = json.dumps({"error": {"message": message, "type": kind, "param": None, "code": code}}).encode()
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


if __name__ == "__main__":
    import uvicorn
    import openai_server as engine

    uvicorn.run(create_app(engine), host=engine.API_HOST, port=engine.API_PORT,
                log_level="info", access_log=False, proxy_headers=False)
