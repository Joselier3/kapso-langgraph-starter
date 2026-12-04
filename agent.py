import operator
from typing import Annotated, Literal

from langchain.chat_models import init_chat_model
from langchain.messages import AnyMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

model = init_chat_model("openai:gpt-6-luna")

# A toy inventory. In production this is your database.
INVENTORY = {
    "log-m240": {"name": "Logitech M240 Silent", "price": 32, "mac": True, "stock": 12},
    "log-m185": {"name": "Logitech M185", "price": 20, "mac": False, "stock": 30},
    "log-mxa3": {"name": "Logitech MX Anywhere 3", "price": 85, "mac": True, "stock": 5},
    "key-k380": {"name": "Logitech K380 (keyboard)", "price": 40, "mac": True, "stock": 0},
}


@tool
def search_products(query: str, max_price: int = 0) -> str:
    """Search the shop's catalog.

    Args:
        query: what the customer is looking for, in free text (e.g. 'wireless mouse for mac')
        max_price: price limit in US dollars (0 = no limit)
    """
    results = []
    for pid, p in INVENTORY.items():
        if max_price and p["price"] > max_price:
            continue
        if "mac" in query.lower() and not p["mac"]:
            continue
        results.append(f"{pid}: {p['name']}, ${p['price']}, {'works with Mac' if p['mac'] else 'not for Mac'}")
    return "\n".join(results) or "No results for that search."


@tool
def check_stock(product_id: str) -> str:
    """Check how many units of a product are in stock.

    Args:
        product_id: the product's id (e.g. 'log-m240')
    """
    p = INVENTORY.get(product_id)
    if not p:
        return f"There is no product {product_id}."
    return f"{p['name']}: {p['stock']} in stock." if p["stock"] else f"{p['name']}: OUT OF STOCK."


@tool
def create_order(product_id: str, quantity: int, address: str) -> str:
    """Create an order. Only call this once the customer confirmed the product, quantity and address.

    Args:
        product_id: the chosen product's id
        quantity: number of units
        address: shipping address
    """
    p = INVENTORY.get(product_id)
    if not p:
        return f"Error: there is no product {product_id}."
    if p["stock"] < quantity:
        return f"Error: only {p['stock']} units of {p['name']} left."
    p["stock"] -= quantity
    return f"Order ORD-4471 created: {quantity}x {p['name']} to {address}. Total: ${p['price'] * quantity}."


tools = [search_products, check_stock, create_order]
tools_by_name = {t.name: t for t in tools}
model_with_tools = model.bind_tools(tools)

SYSTEM = SystemMessage(content=(
    "You are the sales assistant of TechShop, a small electronics shop, and you answer customers on WhatsApp. "
    "Keep replies short. Format for WhatsApp: *bold* and _italics_ only, no Markdown headers, tables or links. "
    "Use the tools to search products, check stock and create orders. "
    "NEVER make up prices, stock or products that didn't come from a tool. "
    "Before creating an order, confirm the product, quantity and shipping address with the customer."
))


class State(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]  # new messages are appended, not replaced


async def llm_call(state: State):
    """The model reads the whole conversation and decides: call a tool, or answer."""
    return {"messages": [await model_with_tools.ainvoke([SYSTEM] + state["messages"])]}


async def tool_node(state: State):
    """Your code runs the tools the model asked for."""
    results = []
    for call in state["messages"][-1].tool_calls:
        observation = await tools_by_name[call["name"]].ainvoke(call["args"])
        results.append(ToolMessage(content=observation, tool_call_id=call["id"]))
    return {"messages": results}


def should_continue(state: State) -> Literal["tool_node", END]:
    return "tool_node" if state["messages"][-1].tool_calls else END


builder = StateGraph(State)
builder.add_node("llm_call", llm_call)
builder.add_node("tool_node", tool_node)
builder.add_edge(START, "llm_call")
builder.add_conditional_edges("llm_call", should_continue, ["tool_node", END])
builder.add_edge("tool_node", "llm_call")

# The checkpointer saves each conversation's messages under a thread_id, so the agent remembers.
agent = builder.compile(checkpointer=InMemorySaver())
