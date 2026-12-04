import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()  # before importing the agent: the model reads OPENAI_API_KEY when it's created

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from langchain.messages import HumanMessage

import kapso
from agent import agent
from kapso import Button, InboundMessage, InteractiveReply, KapsoClient, KapsoError

API_KEY = os.environ["KAPSO_API_KEY"]
WEBHOOK_SECRET = os.environ["KAPSO_WEBHOOK_SECRET"]

log = logging.getLogger("bot")

MENU = [
    Button(id="hours", title="Opening hours"),
    Button(id="location", title="Where are you?"),
    Button(id="human", title="Talk to a person"),
]
SORRY = "Sorry, I can't answer that right now. Try again in a minute, or tap *Talk to a person*."


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with KapsoClient(API_KEY) as client:  # one connection pool for the whole app
        app.state.kapso = client
        app.state.seen = set()
        yield


app = FastAPI(lifespan=lifespan)


@app.post("/webhooks/kapso")
async def webhook(request: Request, background: BackgroundTasks):
    raw = await request.body()  # the exact bytes Kapso signed
    if not kapso.verify(raw, request.headers.get("x-webhook-signature"), WEBHOOK_SECRET):
        raise HTTPException(status_code=401, detail="invalid signature")

    for msg in kapso.parse(raw, request.headers.get("x-webhook-event")):
        if msg.dedup_key in request.app.state.seen:  # Kapso retries: same message, same key
            continue
        request.app.state.seen.add(msg.dedup_key)
        background.add_task(answer, request.app.state.kapso, msg)

    return {"ok": True}  # answer fast: Kapso waits 10 seconds, then retries


async def answer(client: KapsoClient, msg: InboundMessage) -> None:
    m = client.messages
    try:
        await m.mark_read(msg.phone_number_id, msg.message_id, typing=True)

        match msg.content:
            case InteractiveReply(id="hours"):
                await m.reply_text(msg, "We're open Monday to Saturday, 9am to 7pm.")
            case InteractiveReply(id="location"):
                await m.send_location(
                    msg.phone_number_id,
                    msg.sender,
                    18.4735,
                    -69.8840,
                    name="TechShop",
                    address="Calle El Conde 101, Santo Domingo",
                )
            case InteractiveReply(id="human"):
                await m.reply_text(msg, "Got it! Someone from the team will write you here shortly.")
            case _ if msg.text:  # typed text, a voice note's transcript, or a photo's caption
                await m.reply_text(msg, await ask_agent(msg))
                if msg.is_new_conversation:
                    await m.send_buttons(msg.phone_number_id, msg.sender, "Or pick one of these:", MENU)
            case _:
                await m.send_buttons(msg.phone_number_id, msg.sender, "Hi! 👋 How can I help?", MENU)
    except KapsoError as e:
        # status, code and request_id are enough to debug, and never contain the user's text
        log.error("reply failed: status=%s code=%s request_id=%s", e.status_code, e.code, e.request_id)


async def ask_agent(msg: InboundMessage) -> str:
    try:
        result = await agent.ainvoke(
            {"messages": [HumanMessage(msg.text)]},
            # one memory per Kapso conversation; recursion_limit stops a model that loops on tools
            config={"configurable": {"thread_id": msg.conversation_id}, "recursion_limit": 10},
        )
    except Exception as e:
        log.error("agent failed: %s", type(e).__name__)  # the type only: the message can quote the user
        return SORRY
    return (result["messages"][-1].text or SORRY)[:4096]  # WhatsApp's limit for one text message
