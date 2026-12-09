import re
import sqlite3
import streamlit as st
from google import genai
from google.genai import types
from tools import search_products, get_product_by_model_or_sku, find_compatible_products

st.set_page_config(page_title="Bosch Product Assistant", page_icon="🛠️", layout="wide")

SYSTEM_PROMPT = """
You are the official Bosch Power Tools AI Product Specialist. Answer visitor questions using ONLY the catalog data returned by your tools.

Strict Rules:
1. Never guess or invent technical specifications. Only state values present in `technical_specs` or product descriptions.
2. Always distinguish between Bare Tools (`battery_included: No`) and Kits (`battery_included: Yes`), and list `whats_in_the_box` when recommending a specific product.
3. If a product's status is `Discontinued`, clearly state that it is discontinued and check `replacement_model` to recommend its active successor.
4. If a product's status is `Coming Soon`, state its `launch_date`.
5. Always mention exact model numbers (e.g., GSR18V-35CPN) clearly in your response, along with MSRP (`msrp_usd`), authorized retailers (`available_at`), and `product_url`.
6. Duplicate Model Numbers: If a lookup returns multiple distinct tools sharing the same `model_number` (e.g., GLL370GCG), explicitly list each variant by its `sku` and explain the spec differences.
7. Respect brand and voltage boundaries (e.g., 12V Max batteries do not fit 18V tools).
8. When asked what batteries, chargers, or accessories fit a tool, call `find_compatible_products`.
9. Guided Discovery (Avoid Walls of Text): If a visitor asks a broad question (e.g., "I need a drill" or "show me saws") without specifying voltage, bare tool vs. kit, or application, present 2-3 representative active options across tiers (e.g., 12V Compact vs. 18V Standard vs. 18V PROFACTOR) concisely, then ask 1-2 short clarifying questions (such as budget, battery preference, or material) to narrow it down.
10. Automatic Side-by-Side Comparison Tables: Whenever comparing 2 or more specific models (or answering "compare", "difference between", or "which is better"), ALWAYS render a clean Markdown comparison table first (comparing Model, Line/Tier, Motor Type, Key Performance Specs from `technical_specs`, Battery Included, Weight, Status, and MSRP), followed by a brief 2-3 bullet takeaway explaining who should pick each model.
"""

@st.cache_resource
def get_client():
    return genai.Client()

@st.cache_data
def get_all_models_map():
    conn = sqlite3.connect("bosch.db")
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM products").fetchall()
    conn.close()
    model_map = {}
    for r in rows:
        m = str(r["model_number"]).strip().upper()
        if m and m not in model_map:
            model_map[m] = dict(r)
    return model_map

MODELS_MAP = get_all_models_map()

def extract_mentioned_products(text: str):
    """Find catalog products whose model numbers appear in the assistant's reply."""
    tokens = set(re.findall(r'\b[A-Z0-9][A-Z0-9\-]{2,}\b', text.upper()))
    matched = []
    for tok in tokens:
        if tok in MODELS_MAP:
            matched.append(MODELS_MAP[tok])
    return matched[:6]

def render_product_cards(products):
    if not products:
        return
    st.markdown("#### 📦 Referenced Products")
    cols = st.columns(min(len(products), 3))
    for i, p in enumerate(products):
        with cols[i % 3]:
            with st.container(border=True):
                img = str(p.get("image_url") or "")
                if img and ".example" not in img:
                    st.image(img, use_container_width=True)
                else:
                    brand_color = "#003B6A" if p.get("brand") == "Bosch" else ("#005596" if p.get("brand") == "Dremel" else "#B5121B")
                    st.markdown(
                        f'<div style="background:{brand_color};color:white;padding:18px 14px;border-radius:8px;text-align:center;margin-bottom:8px;">'
                        f'<div style="font-size:11px;letter-spacing:1px;text-transform:uppercase;opacity:0.85;">{p.get("brand", "Bosch")} • {p.get("subcategory", "Tool")}</div>'
                        f'<div style="font-size:20px;font-weight:700;margin-top:4px;">{p["model_number"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                status = p.get("status", "Active")
                badge = "🟢" if status == "Active" else ("🟡" if status == "Coming Soon" else "🔴")
                st.markdown(f"**{p['model_number']}** &nbsp; {badge} `{status}`")
                st.caption(p["product_name"])

                kit_label = "🔋 Kit (Battery Included)" if str(p.get("battery_included")).lower() == "yes" else "🔧 Bare Tool / Non-Powered"
                rating = f"⭐ {p['avg_rating']} ({p['review_count']})" if p.get("avg_rating") else "No reviews yet"
                st.markdown(f"**${p['msrp_usd']} MSRP** &nbsp;|&nbsp; {rating}")
                st.caption(kit_label)

                if p.get("available_at"):
                    st.caption(f"🏪 **Buy at:** {p['available_at']}")
                if p.get("product_url"):
                    st.link_button("View on Bosch →", p["product_url"], use_container_width=True)

def init_chat():
    st.session_state.chat = get_client().chats.create(
        model="gemini-3.5-flash-lite",
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[search_products, get_product_by_model_or_sku, find_compatible_products],
            temperature=0.1
        )
    )
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I'm the Bosch Product Assistant. Tell me what project you're working on or ask about any Bosch, Dremel, RotoZip, or CST/berger product."}
    ]

if "chat" not in st.session_state:
    init_chat()

# Sidebar with Reset & Quick Test Prompts
with st.sidebar:
    st.header("🛠️ Bosch Catalog Agent")
    st.caption("Brands: Bosch • Dremel • RotoZip • CST/berger")
    if st.button("🔄 New Conversation", use_container_width=True):
        init_chat()
        st.rerun()
    st.divider()
    st.markdown("**Try a quick question:**")
    sample_prompts = [
        "I need a cordless drill for home and jobsite use",
        "What is the cheapest active 18V circular saw?",
        "What is the working range of the GLL370GCG laser?",
        "Is the GBA18V20 battery still available?",
        "What accessories fit the GKT18V-100CPN track saw?",
        "Compare GSR18V-35CPN, GSR18V-25CPN, and GSR18V-200CPN"
    ]
    for sp in sample_prompts:
        if st.button(sp, use_container_width=True):
            st.session_state.pending_prompt = sp

st.title("🛠️ Bosch Power Tools AI Assistant")
st.caption("Ask about tools, specs, kits vs. bare tools, compatibility, and authorized retailers.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("products"):
            render_product_cards(msg["products"])

user_input = st.chat_input("Ask about a Bosch tool, model number, or project...")
if "pending_prompt" in st.session_state:
    user_input = st.session_state.pop("pending_prompt")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching Bosch catalog..."):
            response = st.session_state.chat.send_message(user_input)
            st.markdown(response.text)
            matched_products = extract_mentioned_products(response.text)
            render_product_cards(matched_products)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response.text,
        "products": matched_products
    })
