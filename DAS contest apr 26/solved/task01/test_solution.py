import os
import json
import copy
from typing import Any
from pathlib import Path
from dataclasses import dataclass, field

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

FOLDER_ID = "{{YANDEX_FOLDER_ID}}"
MODEL_NAME = "gpt-oss-20b"
BASE_URL = "https://ai.api.cloud.yandex.net/v1"
YA_KEY = "{{YANDEX_API_KEY}}"

llm = ChatOpenAI(
    model=MODEL_NAME,
    temperature=0,
    api_key=YA_KEY,
    base_url=BASE_URL,
)


def llm_chat(messages: list, tools: list | None = None) -> AIMessage:
    if tools:
        return llm.bind_tools(tools).invoke(messages)
    return llm.invoke(messages)


CATALOG = [
    {"id": "p1",  "name": "Sony WH-1000XM5",            "category": "headphones", "brand": "Sony",     "price": 349, "color": "black",    "rating": 4.8, "tags": ["wireless", "noise-cancelling", "premium"]},
    {"id": "p2",  "name": "Sony WH-CH720N",              "category": "headphones", "brand": "Sony",     "price": 129, "color": "blue",     "rating": 4.4, "tags": ["wireless", "budget", "noise-cancelling"]},
    {"id": "p3",  "name": "Bose QuietComfort Ultra",     "category": "headphones", "brand": "Bose",     "price": 379, "color": "white",    "rating": 4.7, "tags": ["wireless", "noise-cancelling", "premium"]},
    {"id": "p4",  "name": "Apple AirPods Pro 2",         "category": "earbuds",    "brand": "Apple",    "price": 249, "color": "white",    "rating": 4.6, "tags": ["wireless", "noise-cancelling", "ios"]},
    {"id": "p5",  "name": "Anker Soundcore Liberty 4 NC","category": "earbuds",    "brand": "Anker",    "price": 99,  "color": "black",    "rating": 4.3, "tags": ["wireless", "budget", "noise-cancelling"]},
    {"id": "p6",  "name": "Logitech MX Master 3S",       "category": "mouse",      "brand": "Logitech", "price": 109, "color": "graphite", "rating": 4.8, "tags": ["wireless", "productivity", "premium"]},
    {"id": "p7",  "name": "Logitech Pebble 2",           "category": "mouse",      "brand": "Logitech", "price": 34,  "color": "white",    "rating": 4.2, "tags": ["wireless", "budget", "portable"]},
    {"id": "p8",  "name": "Keychron K2",                 "category": "keyboard",   "brand": "Keychron", "price": 89,  "color": "black",    "rating": 4.5, "tags": ["wireless", "mechanical", "compact"]},
    {"id": "p9",  "name": "NuPhy Air75",                 "category": "keyboard",   "brand": "NuPhy",    "price": 139, "color": "gray",     "rating": 4.6, "tags": ["wireless", "mechanical", "low-profile"]},
    {"id": "p10", "name": "Amazon Kindle Paperwhite",    "category": "ereader",    "brand": "Amazon",   "price": 149, "color": "black",    "rating": 4.7, "tags": ["reading", "portable", "gift"]},
]


@dataclass
class ShopState:
    cart: list = field(default_factory=list)
    last_results: list = field(default_factory=list)


@dataclass
class ToolCallRecord:
    name: str
    args: dict
    result: Any = None


class ToolTracer:
    def __init__(self):
        self.calls: list[ToolCallRecord] = []

    def record(self, name: str, args: dict, result: Any = None) -> None:
        self.calls.append(ToolCallRecord(name=name, args=args, result=result))

    def called(self, name: str) -> bool:
        return any(c.name == name for c in self.calls)

    def get_calls(self, name: str) -> list:
        return [c for c in self.calls if c.name == name]

    def print_trace(self) -> None:
        print("=== Tool Call Trace ===")
        for i, c in enumerate(self.calls, 1):
            print(f"  {i}. {c.name}({json.dumps(c.args, ensure_ascii=False)[:80]})")
            if c.result is not None:
                print(f"     -> {json.dumps(c.result, ensure_ascii=False)[:100]}")
        print("=====================")


class ShopTools:
    def __init__(self, catalog):
        self.catalog = catalog

    def search_products(self, query: str = "", category: str | None = None,
                      brand: str | None = None, max_price: float | None = None,
                      sort_by: str | None = None) -> list:
        results = []
        q_words = query.lower().split() if query else []
        for item in self.catalog:
            hay = f"{item['name']} {item['category']} {item['brand']} {' '.join(item['tags'])}".lower()
            if q_words and not all(w in hay for w in q_words): continue
            if category and item["category"] != category: continue
            if brand and item["brand"].lower() != brand.lower(): continue
            if max_price is not None and item["price"] > float(max_price): continue
            results.append(copy.deepcopy(item))
        if sort_by == "price_asc": results.sort(key=lambda x: x["price"])
        elif sort_by == "rating_desc": results.sort(key=lambda x: -x["rating"])
        return results

    def add_to_cart(self, state: ShopState, product_id: str, quantity: int = 1) -> dict:
        product = next((p for p in self.catalog if p["id"] == product_id), None)
        if not product:
            return {"ok": False, "error": f"Product {product_id} not found"}
        existing = next((r for r in state.cart if r["product_id"] == product_id), None)
        if existing:
            existing["quantity"] += quantity
        else:
            state.cart.append({"product_id": product_id, "name": product["name"],
                            "price": product["price"], "quantity": quantity})
        return {"ok": True, "cart_size": len(state.cart)}


@dataclass
class AgentContext:
    query: str
    max_price: float | None = None
    candidates: list[dict] = field(default_factory=list)
    pros: dict[str, str] = field(default_factory=dict)
    cons: dict[str, str] = field(default_factory=dict)
    best: dict | None = None
    cart_result: dict | None = None


TOOLS = ShopTools(CATALOG)


# ===== TASK 1: Tool-Calling Agent =====

def search_products(query: str = "", category: str | None = None,
                  brand: str | None = None, max_price: float | None = None,
                  sort_by: str | None = None) -> list:
    """Search for products in the catalog.

    Args:
        query: Search query string.
        category: Filter by category (headphones, mouse, keyboard, etc).
        brand: Filter by brand name.
        max_price: Maximum price filter.
        sort_by: Sort results by 'price_asc' or 'rating_desc'.
    """
    return TOOLS.search_products(query=query, category=category, brand=brand, max_price=max_price, sort_by=sort_by)


def add_to_cart(product_id: str, quantity: int = 1) -> dict:
    """Add a product to the shopping cart.

    Args:
        product_id: The product ID to add.
        quantity: Number of items (default 1).
    """
    return TOOLS.add_to_cart(state=ShopState(), product_id=product_id, quantity=quantity)


SHOP_TOOLS_SCHEMA = [
    convert_to_openai_tool(search_products),
    convert_to_openai_tool(add_to_cart),
]


def run_shopping_agent(user_message: str, state: ShopState, tools: ShopTools, tracer: ToolTracer) -> str:
    messages = [HumanMessage(content=user_message)]
    while True:
        response = llm_chat(messages, tools=SHOP_TOOLS_SCHEMA)
        messages.append(response)
        if not response.tool_calls:
            return response.content
        for call in response.tool_calls:
            if call.name == "search_products":
                result = tools.search_products(**call.args)
                state.last_results = result
                tracer.record(call.name, call.args, result)
                messages.append(ToolMessage(content=json.dumps(result), tool_call_id=call.id))
            elif call.name == "add_to_cart":
                result = tools.add_to_cart(state, **call.args)
                tracer.record(call.name, call.args, result)
                messages.append(ToolMessage(content=json.dumps(result), tool_call_id=call.id))


# ===== TASK 2: Memory Agent =====

PROFILE_PATH = Path("user_profile.json")


def load_profile(path: Path = PROFILE_PATH) -> dict:
    if path.exists():
        with open(path, 'r') as f:
            return json.load(f)
    return {}


def save_profile(profile: dict, path: Path = PROFILE_PATH) -> None:
    with open(path, 'w') as f:
        json.dump(profile, f, indent=2)


def update_profile(key: str, value: str, path: Path = PROFILE_PATH) -> dict:
    profile = load_profile(path)
    profile[key] = value
    save_profile(profile, path)
    return {"ok": True, "profile": profile}


SHOP_TOOLS_SCHEMA_WITH_MEMORY = SHOP_TOOLS_SCHEMA + [convert_to_openai_tool(update_profile)]


def run_memory_agent(user_message: str, state: ShopState, tools: ShopTools, tracer: ToolTracer,
                  history: list, profile_path: Path = PROFILE_PATH) -> tuple:
    profile = load_profile(profile_path)
    messages = []
    profile_info = f"User profile: {json.dumps(profile)}" if profile else "No profile saved yet."
    messages.append(SystemMessage(content=f"You are a shopping assistant. {profile_info}"))
    for msg in history:
        messages.append(msg)
    messages.append(HumanMessage(content=user_message))
    while True:
        response = llm_chat(messages, tools=SHOP_TOOLS_SCHEMA_WITH_MEMORY)
        messages.append(response)
        history.append(response)
        if not response.tool_calls:
            return response.content, history
        for call in response.tool_calls:
            if call.name == "search_products":
                result = tools.search_products(**call.args)
                state.last_results = result
                tracer.record(call.name, call.args, result)
                tool_msg = ToolMessage(content=json.dumps(result), tool_call_id=call.id)
                messages.append(tool_msg)
                history.append(tool_msg)
            elif call.name == "add_to_cart":
                result = tools.add_to_cart(state, **call.args)
                tracer.record(call.name, call.args, result)
                tool_msg = ToolMessage(content=json.dumps(result), tool_call_id=call.id)
                messages.append(tool_msg)
                history.append(tool_msg)
            elif call.name == "update_profile":
                result = update_profile(**call.args, path=profile_path)
                tracer.record(call.name, call.args, result)
                tool_msg = ToolMessage(content=json.dumps(result), tool_call_id=call.id)
                messages.append(tool_msg)
                history.append(tool_msg)


# ===== TASK 3: Multi-Agent System =====

@dataclass
class AgentResult:
    response: str
    trace: list
    context: AgentContext


class RetrieverAgent:
    def run(self, ctx: AgentContext, state: ShopState, tools: ShopTools, tracer: ToolTracer) -> AgentContext:
        messages = [SystemMessage(content="Search for products using the search_products tool."),
                   HumanMessage(content=ctx.query)]
        response = llm_chat(messages, tools=[convert_to_openai_tool(search_products)])
        if response.tool_calls:
            for call in response.tool_calls:
                if call.name == "search_products":
                    result = tools.search_products(**call.args)
                    tracer.record("search_products", call.args, result)
                    ctx.candidates = result[:5]
        import re
        m = re.search(r'under\s*(\d+)\s*dollars', ctx.query.lower())
        if m:
            ctx.max_price = float(m.group(1))
        return ctx


class ProsAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        if not ctx.candidates:
            return ctx
        desc = "\n".join([f"{p['id']}: {p['name']} (${p['price']}, rating {p['rating']})" for p in ctx.candidates])
        messages = [SystemMessage(content="For each product, give 1-2 sentences of pros."),
                   HumanMessage(content=f"Products:\n{desc}")]
        response = llm_chat(messages)
        tracer.record("analyze_pros", {}, response.content)
        for line in response.content.strip().split('\n'):
            if ':' in line:
                pid, pros = line.split(':', 1)
                ctx.pros[pid.strip()] = pros.strip()
        return ctx


class ConsAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        if not ctx.candidates:
            return ctx
        desc = "\n".join([f"{p['id']}: {p['name']} (${p['price']}, rating {p['rating']})" for p in ctx.candidates])
        messages = [SystemMessage(content="For each product, give 1-2 sentences of cons."),
                   HumanMessage(content=f"Products:\n{desc}")]
        response = llm_chat(messages)
        tracer.record("analyze_cons", {}, response.content)
        for line in response.content.strip().split('\n'):
            if ':' in line:
                pid, cons = line.split(':', 1)
                ctx.cons[pid.strip()] = cons.strip()
        return ctx


class RankerAgent:
    def run(self, ctx: AgentContext, tracer: ToolTracer) -> AgentContext:
        candidates = ctx.candidates[:]
        if ctx.max_price:
            candidates = [c for c in candidates if c['price'] <= ctx.max_price]
        if not candidates:
            tracer.record("rank_candidates", {}, "No candidates")
            return ctx
        candidates.sort(key=lambda x: (-x['rating'], x['price']))
        ctx.best = candidates[0]
        tracer.record("rank_candidates", {}, ctx.best['id'])
        return ctx


class CoordinatorAgent:
    def __init__(self):
        self.retriever = RetrieverAgent()
        self.pros_agent = ProsAgent()
        self.cons_agent = ConsAgent()
        self.ranker = RankerAgent()

    def run(self, user_message: str, state: ShopState, tools: ShopTools) -> AgentResult:
        trace = []
        ctx = AgentContext(query=user_message)
        ctx = self.retriever.run(ctx, state, tools, ToolTracer())
        trace.append("delegate_retriever")
        ctx = self.pros_agent.run(ctx, ToolTracer())
        trace.append("delegate_pros")
        ctx = self.cons_agent.run(ctx, ToolTracer())
        trace.append("delegate_cons")
        ctx = self.ranker.run(ctx, ToolTracer())
        trace.append("delegate_ranker")
        if ctx.best and "add" in user_message.lower() and "cart" in user_message.lower():
            tools.add_to_cart(state, ctx.best['id'])
            trace.append("delegate_cart")
        if ctx.best:
            p, c = ctx.pros.get(ctx.best['id'], ""), ctx.cons.get(ctx.best['id'], "")
            response = f"{ctx.best['name']} (${ctx.best['price']}, rating {ctx.best['rating']})\nPros: {p}\nCons: {c}"
        else:
            response = "No products found."
        return AgentResult(response=response, trace=trace, context=ctx)


# ===== TESTING =====
if __name__ == "__main__":
    print("=== Task 1 Tests ===")
    
    # Test 1.A
    _s1a = ShopState(); _t1a = ToolTracer()
    _r1a = run_shopping_agent("Find wireless headphones under 150 dollars", _s1a, TOOLS, _t1a)
    _t1a.print_trace()
    assert _t1a.called("search_products"), "FAIL: search_products was not called"
    assert all(p["price"] <= 150 for p in _s1a.last_results)
    print("OK 1.A")

    # Test 1.B
    _s1b = ShopState(); _t1b = ToolTracer()
    _r1b = run_shopping_agent("Find a wireless mouse under 120 dollars and add the cheapest one to cart", _s1b, TOOLS, _t1b)
    assert _t1b.called("search_products") and _t1b.called("add_to_cart")
    assert len(_s1b.cart) == 1 and _s1b.cart[0]["product_id"] == "p7"
    print("OK 1.B")

    # Test 1.C
    _s1c = ShopState(); _t1c = ToolTracer()
    _r1c = run_shopping_agent("Find a wireless keyboard with the best rating and add it to cart", _s1c, TOOLS, _t1c)
    assert _t1c.called("search_products") and _t1c.called("add_to_cart")
    added = next(p for p in CATALOG if p["id"] == _s1c.cart[0]["product_id"])
    assert added["category"] == "keyboard"
    print(f"OK 1.C: '{added['name']}'")

    print("\n=== Task 2 Tests ===")
    
    # Test 2.A
    _p2a = Path("_demo_profile_2a.json")
    if _p2a.exists(): _p2a.unlink()
    _s2a = ShopState(); _t2a = ToolTracer(); _h2a = []
    _r2a, _h2a = run_memory_agent("My name is Anna, I prefer Sony and my budget is 200 dollars", _s2a, TOOLS, _t2a, _h2a, _p2a)
    _prof2a = load_profile(_p2a)
    assert _t2a.called("update_profile") and _prof2a.get("brand") == "Sony"
    print("OK 2.A")

    # Test 2.B
    _p2b = Path("_demo_profile_2b.json")
    save_profile({"name": "Boris", "brand": "Logitech", "max_price": "150"}, _p2b)
    _s2b = ShopState(); _t2b = ToolTracer(); _h2b = []
    _r2b, _ = run_memory_agent("What is my name?", _s2b, TOOLS, _t2b, _h2b, _p2b)
    assert "Boris" in _r2b
    print("OK 2.B")

    print("\n=== Task 3 Tests ===")
    
    # Test 3.A
    _s3a = ShopState()
    _res3a = CoordinatorAgent().run("Find the best wireless mouse under 120 dollars and add it to cart", _s3a, TOOLS)
    assert "delegate_retriever" in _res3a.trace
    assert "delegate_pros" in _res3a.trace and "delegate_cons" in _res3a.trace
    assert "delegate_ranker" in _res3a.trace and "delegate_cart" in _res3a.trace
    assert len(_s3a.cart) == 1 and _s3a.cart[0]["product_id"] == "p6"
    print("OK 3.A")

    # Test 3.B
    _s3b = ShopState()
    _res3b = CoordinatorAgent().run("Find a wireless keyboard", _s3b, TOOLS)
    assert "delegate_retriever" in _res3b.trace
    assert _res3b.context.best is not None
    print("OK 3.B")

    # Test 3.C
    _ctx3c = AgentContext(query="test", candidates=[
        {"id": "x1", "name": "A", "price": 200, "rating": 4.8},
        {"id": "x2", "name": "B", "price": 150, "rating": 4.8},
        {"id": "x3", "name": "C", "price": 100, "rating": 4.5},
    ])
    _tr3c = ToolTracer()
    _ctx3c = RankerAgent().run(_ctx3c, _tr3c)
    assert _ctx3c.best["id"] == "x2" and _tr3c.called("rank_candidates")
    print("OK 3.C")

    # Test 3.D
    _ctx3d = AgentContext(query="mouse", max_price=120.0, candidates=[
        {"id": "expensive", "name": "Super", "price": 200, "rating": 4.9},
        {"id": "p6", "name": "MX Master 3S", "price": 109, "rating": 4.8},
        {"id": "p7", "name": "Pebble 2", "price": 34, "rating": 4.2},
    ])
    _tr3d = ToolTracer()
    _ctx3d = RankerAgent().run(_ctx3d, _tr3d)
    assert _ctx3d.best is not None and _ctx3d.best["id"] == "p6"
    print("OK 3.D")

    print("\n=== ALL TESTS PASSED ===")