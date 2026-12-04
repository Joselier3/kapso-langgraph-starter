# kapso-langgraph-starter

A WhatsApp sales assistant for a small electronics shop, in Python. A customer writes *"I'm looking for a wireless mouse under $50 that works with a Mac"*, and the agent searches the inventory, checks stock, recommends something that exists at a real price, and takes the order once the customer confirms. Opening hours, the address and "talk to a person" are buttons that answer instantly, without calling the model.

This is the code from the tutorial [Build a WhatsApp AI agent in Python with Kapso and LangGraph, step by step](https://www.neuronautasrd.com/en/blog/whatsapp-ai-agent-python-kapso-langgraph-step-by-step), which walks through it one checkpoint at a time. It's also [in Spanish](https://www.neuronautasrd.com/blog/whatsapp-ai-agent-python-kapso-langgraph-step-by-step).

- [Kapso](https://kapso.ai) for the WhatsApp number and webhooks
- [kapso-python](https://github.com/Joselier3/kapso-python) to verify webhooks, parse messages and send replies
- [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) for the agent, with an OpenAI model (`gpt-6-luna`)
- [FastAPI](https://fastapi.tiangolo.com) to receive the webhooks

| File | What's in it |
| --- | --- |
| `agent.py` | The LangGraph agent: three tools over a toy inventory, the system prompt, and memory per conversation. Knows nothing about WhatsApp. |
| `bot.py` | The FastAPI webhook: verify, parse, dedup, then answer in the background with buttons or the agent. |
| `tests/` | Offline tests: signed webhooks in, a mocked Kapso API out, a scripted model. No keys needed. |

## What you need

- Python 3.11 or newer and [uv](https://docs.astral.sh/uv/)
- A free [Kapso](https://kapso.ai) account
- An [OpenAI API key](https://platform.openai.com/api-keys)
- [ngrok](https://ngrok.com) (or any tunnel) so Kapso can reach your laptop
- WhatsApp on your phone

## 1. Get a test number

In your Kapso project, go to **WhatsApp → Sandbox** and click **Add Test Number**. Enter your own WhatsApp number, click **Create**, then **Open WhatsApp** and send the 6-character activation code to the sandbox number.

Then create a project API key in the Kapso dashboard.

## 2. Install

```bash
git clone https://github.com/Joselier3/kapso-langgraph-starter.git
cd kapso-langgraph-starter
uv sync
cp .env.example .env
```

Fill in `KAPSO_API_KEY` and `OPENAI_API_KEY` in `.env`. Leave the webhook secret as it is: Kapso generates it in step 4.

## 3. Run it

```bash
uv run fastapi dev bot.py
```

In a second terminal:

```bash
ngrok http 8000
```

Copy the `https://…ngrok…` URL it prints.

## 4. Point Kapso at your bot

See Kapso's [webhook docs](https://docs.kapso.ai/docs/platform/webhooks/overview#2-register-your-webhook) for the details. In the dashboard:

1. In the sidebar, under **Integrate**, open **Webhooks** and stay on the **WhatsApp** tab.
2. Expand **Sandbox WhatsApp** and click **Add webhook**.
3. Keep **Kapso events** selected.
4. In **Endpoint URL**, paste `https://<your-ngrok-url>/webhooks/kapso`.
5. Under **Events**, check **Message received** (`whatsapp.message.received`).
6. Click **Create webhook**.

![Kapso's "Add webhook endpoint" dialog with Kapso events selected and Message received checked](docs/add-webhook.png)

Copy the new webhook's **Secret** into `.env` as `KAPSO_WEBHOOK_SECRET`, then stop the bot and start it again.

## 5. Talk to it

From your phone, write to the sandbox number:

1. *"Hi, I'm looking for a wireless mouse under $50 that works with a Mac"*. The agent searches and recommends. The menu buttons follow.
2. *"The M240 then. 1 unit to Calle Duarte 12"*. It repeats the order back and asks you to confirm.
3. *"Yes"*. It creates the order.
4. *"Do you have the K380 keyboard?"*. It's out of stock, and the agent should say so.

Tap the buttons and try a voice note too: Kapso transcribes it and the agent answers the transcript.

If nothing happens, check the FastAPI terminal. A `401` means the secret in `.env` doesn't match the webhook's. No request at all means Kapso can't reach the ngrok URL. An apology on every message means the agent is failing, and the log line names the exception.

## Tests

```bash
uv run pytest
```

They run offline: each test sends a signed webhook to `bot.py`, Kapso's API is mocked, and the model is scripted. They cover signature checks, retries, batches, the menu, memory per conversation, the tools, voice notes, senders without a phone number, and every error path.

## Before production

- `InMemorySaver` forgets everything on restart. Use `langgraph-checkpoint-postgres` or `langgraph-checkpoint-sqlite` with the same `thread_id`.
- The dedup `set` only works for one process. Use Redis or a table with a unique column.
- People send several short messages in a row, and each one starts its own agent run. Queue per `conversation_id`, or turn on the webhook's **Debounce rapid messages into batches**.
- `create_order` trusts the model's arguments. Check product, quantity and price in code before charging anyone.
- Free-form messages only go through within 24 hours of the customer's last message. After that you need an approved template, and the sandbox can't send templates.

## Notes

kapso-python is a community SDK, not affiliated with Kapso, and still alpha.

MIT licensed.
