"""Offline harness: signed Kapso webhooks in, a mocked Kapso API out, a scripted model in between.

No keys and no network. The payloads follow Kapso's documented `whatsapp.message.received`
example (https://docs.kapso.ai/docs/platform/webhooks/message-events), with fictional values.
"""

import copy
import hashlib
import hmac
import json
import os

os.environ.setdefault("KAPSO_API_KEY", "test-key")
os.environ.setdefault("KAPSO_WEBHOOK_SECRET", "test-secret")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-real")

import httpx
import kapso
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import agent
import bot

SECRET = os.environ["KAPSO_WEBHOOK_SECRET"].encode()
PHONE = "16315551181"

RECEIVED = {
    "message": {
        "id": "wamid.123",
        "timestamp": "1730092800",
        "type": "text",
        "from": PHONE,
        "from_user_id": "US.13491208655302741918",
        "text": {"body": "Hello"},
        "kapso": {"direction": "inbound", "status": "received", "origin": "cloud_api", "has_media": False, "content": "Hello"},
    },
    "conversation": {
        "id": "conv_123",
        "contact_name": "John Doe",
        "phone_number": PHONE,
        "business_scoped_user_id": "US.13491208655302741918",
        "status": "active",
        "phone_number_id": "123456789012345",
    },
    "is_new_conversation": True,
    "phone_number_id": "123456789012345",
}


class ScriptedModel(BaseChatModel):
    """Answers with the next scripted AIMessage (or raises it) and records what it was given."""

    script: list = []
    seen: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return ChatResult(generations=[ChatGeneration(message=nxt)])


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def received(wamid: str, text: str = "Hello", conv: str = "conv_123", new: bool = False, message: dict | None = None) -> dict:
    body = copy.deepcopy(RECEIVED)
    body["message"]["id"] = wamid
    body["conversation"]["id"] = conv
    body["is_new_conversation"] = new
    if message is None:
        body["message"]["text"] = {"body": text}
        body["message"]["kapso"]["content"] = text
    else:
        body["message"].pop("text")
        body["message"]["kapso"]["content"] = ""
        body["message"].update(message)
    return body


class Harness:
    def __init__(self, client: TestClient, model: ScriptedModel):
        self.client = client
        self.model = model
        self.api: list[dict] = []
        self.api_status = 200

    def deliver(self, body: dict, event: str = "whatsapp.message.received", secret: bytes | None = SECRET):
        raw = json.dumps(body).encode()
        headers = {"x-webhook-event": event, "content-type": "application/json"}
        if secret is not None:
            headers["x-webhook-signature"] = hmac.new(secret, raw, hashlib.sha256).hexdigest()
        return self.client.post("/webhooks/kapso", content=raw, headers=headers)

    @property
    def sent(self) -> list[dict]:
        """Message sends (text, buttons, location...), without the mark-read call."""
        return [c for c in self.api if c and c.get("type")]


@pytest.fixture
def h(monkeypatch):
    model = ScriptedModel(script=[], seen=[])
    monkeypatch.setattr(agent, "model_with_tools", model)  # llm_call reads this module global
    monkeypatch.setattr(agent, "INVENTORY", copy.deepcopy(agent.INVENTORY))  # orders change stock

    harness: Harness

    def handler(request: httpx.Request) -> httpx.Response:
        harness.api.append(json.loads(request.content) if request.content else {})
        if harness.api_status != 200:
            error = {"message": "(#131047) Re-engagement message", "code": 131047, "type": "OAuthException"}
            return httpx.Response(harness.api_status, json={"error": error})
        return httpx.Response(200, json={"success": True, "messaging_product": "whatsapp", "messages": [{"id": "wamid.OUT"}]})

    real_client = kapso.KapsoClient
    monkeypatch.setattr(
        bot, "KapsoClient", lambda key, **kw: real_client(key, http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    )
    with TestClient(bot.app) as client:
        harness = Harness(client, model)
        yield harness
