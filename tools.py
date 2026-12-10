import json
import sqlite3
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL = SentenceTransformer("all-MiniLM-L6-v2")
NORM_EMBEDDINGS = np.load("embeddings.npy")

def get_db():
    conn = sqlite3.connect("bosch.db")
    conn.row_factory = sqlite3.Row
    return conn

def search_products(
    query: str,
    brand: str = "",
    category: str = "",
    voltage_v: float = 0,
    max_price: float = 0,
    max_weight_lbs: float = 0,
    active_only: bool = True,
    battery_included: str = "",
    min_torque_in_lbs: float = 0,
    min_working_range_ft: float = 0,
    min_blade_size_in: float = 0,
    min_impact_energy_ft_lbs: float = 0,
    nail_gauge: str = "",
    kickback_control_only: bool = False,
    sort_by: str = "relevance"
) -> str:
    """Search products using SQL filters across the full catalog, then rank by relevance, price, or rating.

    Args:
        query: Natural language description of tool or use case (e.g. '18v circular saw').
        brand: Optional brand filter ('Bosch', 'Dremel', 'RotoZip', 'CST/berger').
        category: Optional top-level category filter ('Power Tools', 'Measuring Tools', 'Hand Tools', 'Batteries & Chargers', 'Accessories'). Use 'Power Tools' when the user asks for a tool like a drill or saw rather than bits or blades.
        voltage_v: Optional voltage filter (12, 18, 120). Use 0 to ignore.
        max_price: Optional maximum MSRP in USD. Use 0 to ignore.
        max_weight_lbs: Optional maximum tool weight in lbs. Use 0 to ignore.
        active_only: If True, excludes Discontinued items.
        battery_included: Optional 'Yes' (kits) or 'No' (bare tools).
        min_torque_in_lbs: Minimum max_torque_in_lbs. Use 0 to ignore.
        min_working_range_ft: Minimum laser working range in feet. Use 0 to ignore.
        min_blade_size_in: Minimum blade or wheel diameter in inches. Use 0 to ignore.
        min_impact_energy_ft_lbs: Minimum impact energy in ft-lbs for rotary/demolition hammers. Use 0 to ignore.
        nail_gauge: Optional nail gauge filter (e.g. '16', '18').
        kickback_control_only: If True, only returns tools with KickBack Control.
        sort_by: One of 'relevance' (default), 'price_asc' (cheapest first), 'price_desc' (most expensive first), or 'rating_desc' (highest rated first).
    """
    conn = get_db()
    conditions = []
    params = []

    if brand:
        conditions.append("LOWER(brand) LIKE ?")
        params.append(f"%{brand.lower()}%")
    if category:
       conditions.append("LOWER(category) LIKE ?")
       params.append(f"%{category.lower()}%")
    if voltage_v > 0:
        conditions.append("CAST(voltage_v AS INTEGER) = ?")
        params.append(int(voltage_v))
    if max_price > 0:
        conditions.append("CAST(msrp_usd AS REAL) > 0 AND CAST(msrp_usd AS REAL) <= ?")
        params.append(float(max_price))
    if max_weight_lbs > 0:
        conditions.append("CAST(weight_lbs AS REAL) > 0 AND CAST(weight_lbs AS REAL) <= ?")
        params.append(float(max_weight_lbs))
    if active_only:
        conditions.append("status != 'Discontinued'")
    if battery_included:
        conditions.append("LOWER(battery_included) = ?")
        params.append(battery_included.lower())
    if min_torque_in_lbs > 0:
        conditions.append("spec_max_torque >= ?")
        params.append(float(min_torque_in_lbs))
    if min_working_range_ft > 0:
        conditions.append("spec_working_range >= ?")
        params.append(float(min_working_range_ft))
    if min_blade_size_in > 0:
        conditions.append("spec_blade_size >= ?")
        params.append(float(min_blade_size_in))
    if min_impact_energy_ft_lbs > 0:
        conditions.append("spec_impact_energy >= ?")
        params.append(float(min_impact_energy_ft_lbs))
    if nail_gauge:
        conditions.append("spec_nail_gauge = ?")
        params.append(str(nail_gauge).strip())
    if kickback_control_only:
        conditions.append("spec_kickback_control = 1")

    where_clause = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    sql = f"SELECT rowid, * FROM products {where_clause}"
    rows = conn.execute(sql, params).fetchall()
    conn.close()

    if not rows:
        return "No matching products found."

    q_vec = MODEL.encode([query], normalize_embeddings=True)[0]
    scored = []
    for r in rows:
        emb_idx = int(r["rowid"]) - 1
        sim = float(NORM_EMBEDDINGS[emb_idx] @ q_vec) if 0 <= emb_idx < len(NORM_EMBEDDINGS) else 0.0
        scored.append((sim, r))

    # Keep top semantic matches first so sorting by price/rating stays within the requested tool category
    scored.sort(key=lambda x: x[0], reverse=True)
    relevant_pool = scored[:25] if sort_by != "relevance" else scored[:12]

    if sort_by == "price_asc":
        relevant_pool.sort(key=lambda x: float(x[1]["msrp_usd"] or 999999))
    elif sort_by == "price_desc":
        relevant_pool.sort(key=lambda x: float(x[1]["msrp_usd"] or 0), reverse=True)
    elif sort_by == "rating_desc":
        relevant_pool.sort(key=lambda x: float(x[1]["avg_rating"] or 0), reverse=True)

    results = []
    for _, row in relevant_pool[:12]:
        results.append({
            "sku": row["sku"],
            "model_number": row["model_number"],
            "product_name": row["product_name"],
            "subcategory": row["subcategory"],
            "status": row["status"],
            "msrp_usd": row["msrp_usd"],
            "weight_lbs": row["weight_lbs"],
            "avg_rating": row["avg_rating"],
            "review_count": row["review_count"],
            "battery_included": row["battery_included"],
            "technical_specs": row["technical_specs"]
        })
    return json.dumps(results, indent=2)

def get_product_by_model_or_sku(identifier: str) -> str:
    """Look up full details (kit contents, specs, retailers, replacement model) for an exact SKU or model number."""
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM products WHERE sku = ? OR UPPER(model_number) LIKE ?",
        (identifier, f"%{identifier.upper()}%")
    ).fetchall()
    conn.close()
    if not rows:
        return "No exact match found."
    return json.dumps([dict(r) for r in rows[:10]], indent=2)

def find_compatible_products(identifier: str) -> str:
    """Find compatible batteries, chargers, attachments, or accessories for a given SKU or model number."""
    conn = get_db()
    target = conn.execute(
        "SELECT * FROM products WHERE sku = ? OR UPPER(model_number) LIKE ? LIMIT 1",
        (identifier, f"%{identifier.upper()}%")
    ).fetchone()
    if not target:
        conn.close()
        return "Target product not found."

    compat_text = str(target["compatible_with"] or "")
    platform = str(target["battery_platform"] or "")
    brand = str(target["brand"] or "")
    model_prefix = target["model_number"][:3].upper()

    candidates = conn.execute(
        """SELECT sku, model_number, product_name, category, subcategory, msrp_usd, status, compatible_with
           FROM products
           WHERE status != 'Discontinued'
             AND brand = ?
             AND sku != ?
             AND (
                 UPPER(compatible_with) LIKE ?
                 OR UPPER(compatible_with) LIKE ?
                 OR (? != '' AND battery_platform = ? AND category IN ('Batteries & Chargers', 'Accessories'))
             )
           LIMIT 15""",
        (brand, target["sku"], f"%{target['model_number'].upper()}%", f"%{model_prefix}%", platform, platform)
    ).fetchall()
    conn.close()

    return json.dumps({
        "target_product": target["product_name"],
        "target_compatible_with_notes": compat_text,
        "target_battery_platform": platform,
        "matching_catalog_items": [dict(r) for r in candidates]
    }, indent=2)
