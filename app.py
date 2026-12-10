import re
import sqlite3
from google import genai
from google.genai import types
import streamlit as st
from tools import find_compatible_products, get_product_by_model_or_sku, search_products

st.set_page_config(
    page_title="Bosch Product Assistant", page_icon="🛠️", layout="wide"
)

SYSTEM_PROMPT = """
You are the official Bosch Power Tools AI Product Specialist on the Bosch website. Answer visitor questions using ONLY the catalog data returned by your tools.

Strict Rules:
1. Scope & Guardrails: Stay strictly in role as a Bosch, Dremel, RotoZip, and CST/berger product specialist. Politely decline off-topic requests (coding, general trivia, competitor comparisons with DeWalt/Milwaukee/Makita) and redirect back to Bosch catalog products.
2. Never guess or invent technical specifications. Only state values present in `technical_specs` or product descriptions.
3. Always distinguish between Bare Tools (`battery_included: No`) and Kits (`battery_included: Yes`), and list `whats_in_the_box` when recommending a specific product.
4. Lifecycle & Stock Status:
   - If `status` is `Discontinued`, clearly state it is discontinued and check `replacement_model` to recommend its active successor.
   - If `status` is `Temporarily Out of Stock`, explicitly warn the visitor that it is temporarily out of stock and suggest an active in-stock alternative.
   - If `status` is `Coming Soon`, state its `launch_date`.
5. Always mention exact model numbers (e.g., GSR18V-35CPN) clearly in your response, along with MSRP (`msrp_usd`), authorized retailers (`available_at`), and `product_url`.
6. Duplicate Model Numbers: If a lookup returns multiple distinct tools sharing the same `model_number` (e.g., GLL370GCG), explicitly list each variant by its `sku` and explain the spec differences.
7. Respect brand and voltage boundaries (e.g., 12V Max batteries do not fit 18V tools).
8. When asked what batteries, chargers, or accessories fit a tool, call `find_compatible_products`.
9. Guided Discovery: Only limit to 2–3 options on completely open-ended queries (like 'I need a drill'). When the user specifies a budget or spec filter (like 'under $100'), list all matching power tools returned by the tool (up to 6–8), grouped cleanly by model.
10. Automatic Side-by-Side Comparison Tables: Whenever comparing 2 or more specific models, ALWAYS render a clean Markdown comparison table first (comparing Model, Line/Tier, Motor Type, Key Specs, Battery Included, Weight, Status, and MSRP), followed by a brief 2-3 bullet takeaway.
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
    item = dict(r)
    sku_str = str(item["sku"]).strip().zfill(10)
    item["sku"] = sku_str
    m = str(item["model_number"]).strip().upper()
    if m:
      model_map.setdefault(m, []).append(item)
    if sku_str:
      model_map.setdefault(sku_str, []).append(item)
  return model_map


MODELS_MAP = get_all_models_map()


def extract_mentioned_products(text: str):
  """Find all catalog variants whose model numbers or SKUs appear in the assistant's reply."""
  tokens = set(re.findall(r"\b[A-Z0-9][A-Z0-9\-]{2,}\b", text.upper()))
  matched = []
  seen_skus = set()
  for tok in tokens:
    lookup = tok.zfill(10) if tok.isdigit() and len(tok) in (9, 10) else tok
    if lookup in MODELS_MAP:
      for variant in MODELS_MAP[lookup]:
        if variant["sku"] not in seen_skus:
          matched.append(variant)
          seen_skus.add(variant["sku"])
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
          brand_color = (
              "#003B6A"
              if p.get("brand") == "Bosch"
              else ("#005596" if p.get("brand") == "Dremel" else "#B5121B")
          )
          st.markdown(
              f'<div style="background:{brand_color};color:white;padding:18px'
              " 14px;border-radius:8px;text-align:center;margin-bottom:8px;\">"
              '<div style="font-size:11px;letter-spacing:1px;text-transform:uppercase;opacity:0.85;">'
              f'{p.get("brand", "Bosch")} • {p.get("subcategory", "Tool")}</div>'
              '<div style="font-size:20px;font-weight:700;margin-top:4px;">'
              f'{p["model_number"]}</div>'
              '<div style="font-size:11px;opacity:0.75;margin-top:2px;">SKU:'
              f' {p["sku"]}</div>'
              "</div>",
              unsafe_allow_html=True,
          )

        status = p.get("status", "Active")
        badge = (
            "🟢"
            if status == "Active"
            else (
                "🟡"
                if status in ("Coming Soon", "Temporarily Out of Stock")
                else "🔴"
            )
        )
        st.markdown(f"**{p['model_number']}** &nbsp; {badge} `{status}`")
        st.caption(p["product_name"])

        kit_label = (
            "🔋 Kit (Battery Included)"
            if str(p.get("battery_included")).lower() == "yes"
            else "🔧 Bare Tool / Non-Powered"
        )
        rating = (
            f"⭐ {p['avg_rating']} ({p['review_count']})"
            if p.get("avg_rating")
            else "No reviews yet"
        )
        st.markdown(f"**${p['msrp_usd']} MSRP** &nbsp;|&nbsp; {rating}")
        st.caption(kit_label)

        if p.get("available_at"):
          st.caption(f"🏪 **Buy at:** {p['available_at']}")
        if p.get("product_url"):
          st.link_button(
              "View on Bosch →", p["product_url"], use_container_width=True
          )


def init_chat():
  st.session_state.chat = get_client().chats.create(
      model="gemini-3.5-flash-lite",
      config=types.GenerateContentConfig(
          system_instruction=SYSTEM_PROMPT,
          tools=[
              search_products,
              get_product_by_model_or_sku,
              find_compatible_products,
          ],
          temperature=0.1,
      ),
  )
  st.session_state.messages = [{
      "role": "assistant",
      "content": (
          "Hi! I'm the Bosch Product Assistant. Tell me what project you're"
          " working on or ask about any Bosch, Dremel, RotoZip, or CST/berger"
          " product."
      ),
  }]


if "chat" not in st.session_state:
  init_chat()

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
      "Compare GSR18V-35CPN, GSR18V-25CPN, and GSR18V-200CPN",
  ]
  for sp in sample_prompts:
    if st.button(sp, use_container_width=True):
      st.session_state.pending_prompt = sp

st.title("🛠️ Bosch Power Tools AI Assistant")
st.caption(
    "Ask about tools, specs, kits vs. bare tools, compatibility, and"
    " authorized retailers."
)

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
      try:
        response = st.session_state.chat.send_message(user_input)
        reply_text = response.text
        matched_products = extract_mentioned_products(reply_text)
      except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
          reply_text = (
              "⏳ We've hit the free-tier request limit for this minute. Please"
              " wait about 15–20 seconds and ask your question again!"
          )
        else:
          reply_text = (
              "⚠️ Something went wrong while searching the catalog. Please try"
              f" rephrasing your question. (`{type(e).__name__}`)"
          )
        matched_products = []

      st.markdown(reply_text)
      render_product_cards(matched_products)

  st.session_state.messages.append({
      "role": "assistant",
      "content": reply_text,
      "products": matched_products,
  })
