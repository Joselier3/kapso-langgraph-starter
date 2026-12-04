import copy
import logging
import uuid

from langchain_core.messages import AIMessage

import bot
from conftest import PHONE, received, tool_call


def new_id() -> str:
    return f"wamid.{uuid.uuid4().hex}"


def new_conv() -> str:
    return f"conv_{uuid.uuid4().hex}"


# --- Receiving ---


def test_rejects_wrong_or_missing_signature(h):
    assert h.deliver(received(new_id()), secret=b"wrong").status_code == 401
    assert h.deliver(received(new_id()), secret=None).status_code == 401
    assert h.api == []


def test_status_events_are_acknowledged_and_ignored(h):
    status = {"message": {"id": "wamid.1", "kapso": {"direction": "outbound", "status": "delivered"}}, "phone_number_id": "123"}
    assert h.deliver(status, event="whatsapp.message.delivered").status_code == 200
    assert h.api == []


def test_retried_delivery_runs_once(h):
    h.model.script[:] = [AIMessage(content="Hi!")]
    body = received(new_id(), conv=new_conv())
    h.deliver(body)
    h.deliver(body)
    assert len(h.model.seen) == 1
    assert len(h.sent) == 1


def test_batched_delivery_answers_each_message(h):
    conv = new_conv()
    items = [received(new_id(), text=t, conv=conv) for t in ("hi", "a mouse", "for mac")]
    batch = {"type": "whatsapp.message.received", "batch": True, "data": items, "batch_info": {"size": 3}}
    h.model.script[:] = [AIMessage(content=str(i)) for i in range(3)]
    assert h.deliver(batch).status_code == 200
    assert len(h.model.seen) == 3


# --- The agent ---


def test_text_goes_to_agent_then_menu_on_new_conversation(h):
    h.model.script[:] = [
        tool_call("search_products", {"query": "wireless mouse mac", "max_price": 50}),
        AIMessage(content="The *Logitech M240 Silent* is $32 and works with Mac."),
    ]
    h.deliver(received(new_id(), text="A wireless mouse under $50 for Mac", conv=new_conv(), new=True))

    read = [c for c in h.api if c.get("status") == "read"]
    assert read and read[0]["typing_indicator"] == {"type": "text"}
    assert [c["type"] for c in h.sent] == ["text", "interactive"]
    assert h.sent[0]["to"] == PHONE
    assert "M240" in h.sent[0]["text"]["body"]

    tool_result = [m for m in h.model.seen[-1] if m.type == "tool"][0].content
    assert "log-m240" in tool_result and "log-mxa3" not in tool_result and "log-m185" not in tool_result
    assert h.model.seen[-1][0].type == "system"


def test_no_menu_after_the_first_message(h):
    h.model.script[:] = [AIMessage(content="Sure.")]
    h.deliver(received(new_id(), conv=new_conv(), new=False))
    assert [c["type"] for c in h.sent] == ["text"]


def test_memory_is_per_conversation(h):
    conv = new_conv()
    h.model.script[:] = [AIMessage(content="one"), AIMessage(content="two"), AIMessage(content="fresh")]
    h.deliver(received(new_id(), text="first", conv=conv))
    h.deliver(received(new_id(), text="second", conv=conv))
    assert [m.type for m in h.model.seen[-1]].count("human") == 2
    h.deliver(received(new_id(), text="other", conv=new_conv()))
    assert [m.type for m in h.model.seen[-1]].count("human") == 1


def test_order_and_stock_tools(h):
    import agent

    h.model.script[:] = [
        tool_call("create_order", {"product_id": "log-m240", "quantity": 1, "address": "Calle Duarte 12"}),
        AIMessage(content="Done! Order ORD-4471."),
        tool_call("check_stock", {"product_id": "key-k380"}),
        AIMessage(content="Sorry, the K380 is out of stock."),
    ]
    before = agent.INVENTORY["log-m240"]["stock"]
    conv = new_conv()
    h.deliver(received(new_id(), text="Yes", conv=conv))
    assert agent.INVENTORY["log-m240"]["stock"] == before - 1
    h.deliver(received(new_id(), text="Do you have the K380?", conv=conv))
    assert "OUT OF STOCK" in [m for m in h.model.seen[-1] if m.type == "tool"][-1].content


def test_voice_note_transcript_goes_to_agent(h):
    audio = {
        "type": "audio",
        "audio": {"id": "media.1", "mime_type": "audio/ogg; codecs=opus", "voice": True},
        "kapso": {"direction": "inbound", "has_media": True, "transcript": {"text": "Do you have mice?"}},
    }
    h.model.script[:] = [AIMessage(content="Yes!")]
    h.deliver(received(new_id(), conv=new_conv(), message=audio))
    assert h.model.seen[-1][-1].content == "Do you have mice?"


# --- Buttons and the menu ---


def test_buttons_answer_without_the_model(h):
    for button_id, expected in (("hours", "text"), ("location", "location"), ("human", "text")):
        h.api.clear()
        tap = {"type": "interactive", "interactive": {"type": "button_reply", "button_reply": {"id": button_id, "title": "x"}}}
        h.deliver(received(new_id(), message=tap))
        assert [c["type"] for c in h.sent] == [expected]
    assert h.model.seen == []


def test_message_without_text_gets_the_menu(h):
    sticker = {"type": "sticker", "sticker": {"id": "media.2", "mime_type": "image/webp", "animated": False}}
    h.deliver(received(new_id(), message=sticker))
    assert h.sent[0]["type"] == "interactive"
    assert len(h.sent[0]["interactive"]["action"]["buttons"]) == 3


def test_username_only_sender_is_answered_by_user_id(h):
    body = received(new_id(), conv=new_conv(), new=True)
    body["message"].pop("from")
    body["conversation"]["phone_number"] = None
    h.model.script[:] = [AIMessage(content="Hi")]
    h.deliver(body)
    assert len(h.sent) == 2
    assert all(c.get("recipient") and not c.get("to") for c in h.sent)


# --- When things go wrong ---


def test_agent_failure_sends_sorry_and_logs_type_only(h, caplog):
    h.model.script[:] = [RuntimeError("customer wrote: my card is 4111")]
    with caplog.at_level(logging.ERROR, logger="bot"):
        h.deliver(received(new_id(), conv=new_conv()))
    assert h.sent[0]["text"]["body"] == bot.SORRY
    assert "agent failed: RuntimeError" in caplog.text and "4111" not in caplog.text


def test_tool_loop_is_stopped_by_recursion_limit(h, caplog):
    h.model.script[:] = [tool_call("check_stock", {"product_id": "log-m240"}, f"c{i}") for i in range(20)]
    with caplog.at_level(logging.ERROR, logger="bot"):
        h.deliver(received(new_id(), conv=new_conv()))
    assert "GraphRecursionError" in caplog.text
    assert h.sent[0]["text"]["body"] == bot.SORRY


def test_long_answer_is_cut_to_whatsapp_limit_and_empty_gets_sorry(h):
    h.model.script[:] = [AIMessage(content="x" * 5000), AIMessage(content="")]
    h.deliver(received(new_id(), conv=new_conv()))
    h.deliver(received(new_id(), conv=new_conv()))
    assert len(h.sent[0]["text"]["body"]) == 4096
    assert h.sent[1]["text"]["body"] == bot.SORRY


def test_kapso_error_is_logged_without_provider_text(h, caplog):
    h.api_status = 400
    h.model.script[:] = [AIMessage(content="hi")]
    with caplog.at_level(logging.ERROR, logger="bot"):
        assert h.deliver(received(new_id(), conv=new_conv())).status_code == 200
    assert "reply failed: status=400 code=131047" in caplog.text
    assert "Re-engagement" not in caplog.text
