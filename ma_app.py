# ═══════════════════════════════════════════════════════════════════════════
#  M&A Merger Model  |  Samaksh Sha  |  Finance & Economics, FLAME University
#  Accretion / Dilution · Combined P&L · PPA · Contribution · Sensitivity
#  5 pre-fitted Indian deals  +  custom deal builder with yfinance
# ═══════════════════════════════════════════════════════════════════════════

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────
st.set_page_config(
    page_title="M&A Model Engine · Samaksh Sha",
    page_icon="🤝", layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stSidebar"]      { background:#0c0c0c; border-right:1px solid #1e1e1e; }
[data-testid="stSidebar"] *    { color:#e2e8f0 !important; }
.metric-card { background:#111; border:1px solid #1e1e1e; border-radius:8px;
               padding:14px 16px; text-align:center; }
.m-label { font-size:10px; color:#64748b; text-transform:uppercase;
            letter-spacing:.08em; margin-bottom:4px; }
.m-value { font-size:20px; font-weight:700; }
.m-sub   { font-size:11px; color:#475569; margin-top:2px; }
.sec     { font-size:10px; font-weight:600; text-transform:uppercase;
            letter-spacing:.09em; color:#475569; border-bottom:1px solid #1e1e1e;
            padding-bottom:5px; margin:18px 0 10px; }
.explain-box { background:#0d1117; border:1px solid #21262d; border-radius:8px;
               padding:14px 16px; margin:8px 0 14px; font-size:12px;
               color:#8b949e; line-height:1.7; }
.explain-box b  { color:#58a6ff; font-weight:600; }
.explain-box .calc { background:#161b22; border-radius:4px; padding:4px 8px;
                     font-family:monospace; color:#79c0ff; font-size:11px;
                     display:inline-block; margin:3px 0; }
.explain-box ul { margin:6px 0 6px 16px; padding:0; }
.explain-box li { margin:3px 0; }
.chart-explain  { background:#0d1117; border-left:3px solid #388bfd;
                  border-radius:0 6px 6px 0; padding:10px 14px;
                  font-size:12px; color:#8b949e; margin:4px 0 14px; line-height:1.65; }
.accretive  { background:#0f2318; border:1px solid #238636; border-radius:8px; padding:14px 18px; }
.dilutive   { background:#1a0909; border:1px solid #da3633; border-radius:8px; padding:14px 18px; }
.neutral    { background:#1c1407; border:1px solid #9e6a03; border-radius:8px; padding:14px 18px; }
.thesis     { background:#111; border-left:3px solid #3b82f6;
              border-radius:0 6px 6px 0; padding:10px 14px;
              font-size:12px; color:#94a3b8; margin:8px 0; }
.tag        { display:inline-block; font-size:10px; border-radius:4px;
              padding:2px 7px; margin:2px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# ── CORE M&A MATH ENGINE ─────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def run_ma_model(p: dict) -> dict:
    """
    Institutional M&A Accretion / Dilution Engine.
    All monetary values in INR Crores.

    Required keys in p (acquiror prefix = acq_, target prefix = tgt_):
      acq_revenue, acq_ni, acq_shares (Cr), acq_eps, acq_share_price, acq_tax_rate
      tgt_revenue, tgt_ni, tgt_shares (Cr), tgt_eps, tgt_share_price, tgt_net_assets
      deal_value (₹ Cr total equity consideration)
      premium_pct (% over target market cap)
      cash_pct (0–100), stock_pct (0–100)  → must sum to 100
      debt_raised (₹ Cr for cash portion), debt_rate (%)
      cash_from_balance_sheet (₹ Cr acquiror uses own cash)
      revenue_synergies (₹ Cr annual), cost_synergies (₹ Cr annual)
      integration_costs (₹ Cr one-time)
      intangible_da (₹ Cr/yr — D&A on acquired intangibles from PPA)
    """
    tax = p["acq_tax_rate"] / 100

    # ── 1. Transaction price ────────────────────────────────────────────
    tgt_mktcap      = p["tgt_share_price"] * p["tgt_shares"]
    offer_per_share = p["tgt_share_price"] * (1 + p["premium_pct"] / 100)
    deal_value      = offer_per_share * p["tgt_shares"]

    # ── 2. Consideration split ──────────────────────────────────────────
    cash_portion  = deal_value * p["cash_pct"]  / 100
    stock_portion = deal_value * p["stock_pct"] / 100

    # ── 3. New shares issued (stock consideration only) ─────────────────
    new_shares     = stock_portion / p["acq_share_price"] if p["acq_share_price"] > 0 else 0
    exchange_ratio = new_shares / p["tgt_shares"] if p["tgt_shares"] > 0 else 0
    combined_shares = p["acq_shares"] + new_shares

    # ── 4. Financing costs (after-tax) ──────────────────────────────────
    interest_expense    = p["debt_raised"]              * p["debt_rate"] / 100
    opportunity_cost_bt = p["cash_from_balance_sheet"]  * 0.065          # 6.5% alt return
    at_interest         = interest_expense    * (1 - tax)
    at_opp_cost         = opportunity_cost_bt * (1 - tax)
    total_financing_cost_at = at_interest + at_opp_cost

    # ── 5. Synergies (after-tax) ────────────────────────────────────────
    gross_synergies  = p["revenue_synergies"] + p["cost_synergies"]
    at_synergies     = gross_synergies * (1 - tax)

    # ── 6. PPA D&A (after-tax) ──────────────────────────────────────────
    at_ppa_da = p["intangible_da"] * (1 - tax)

    # ── 7. Pro-forma combined net income ────────────────────────────────
    proforma_ni = (
        p["acq_ni"]
        + p["tgt_ni"]
        + at_synergies
        - total_financing_cost_at
        - at_ppa_da
    )

    # ── 8. Pro-forma EPS and accretion/dilution ─────────────────────────
    proforma_eps       = proforma_ni / combined_shares if combined_shares > 0 else 0
    standalone_eps     = p["acq_ni"] / p["acq_shares"] if p["acq_shares"] > 0 else 0
    ad_pct             = (proforma_eps - standalone_eps) / abs(standalone_eps) * 100 if standalone_eps != 0 else 0

    # ── 9. Purchase Price Allocation ────────────────────────────────────
    goodwill           = max(0.0, deal_value - p["tgt_net_assets"])
    intangibles_valued = p["intangible_da"] * 10  # rough: 10yr useful life

    # ── 10. Break-even synergies ────────────────────────────────────────
    # Synergies (pre-tax) needed to make deal EPS-neutral
    eps_gap          = standalone_eps - proforma_eps  # positive if dilutive
    ni_gap           = eps_gap * combined_shares
    breakeven_at     = max(0.0, ni_gap)
    breakeven_pretax = breakeven_at / (1 - tax) if (1 - tax) > 0 else 0

    # ── 11. Implied deal multiples ──────────────────────────────────────
    tgt_ebitda    = p["tgt_revenue"] * p.get("tgt_ebitda_margin", 15) / 100
    ev_revenue    = deal_value / p["tgt_revenue"]  if p["tgt_revenue"] > 0 else None
    ev_ebitda     = deal_value / tgt_ebitda         if tgt_ebitda > 0       else None
    pe_paid       = offer_per_share / p["tgt_eps"]  if p["tgt_eps"] > 0    else None

    # ── 12. Contribution analysis ───────────────────────────────────────
    combined_rev     = p["acq_revenue"] + p["tgt_revenue"]
    acq_rev_pct      = p["acq_revenue"] / combined_rev * 100 if combined_rev > 0 else 0
    tgt_rev_pct      = p["tgt_revenue"] / combined_rev * 100 if combined_rev > 0 else 0
    acq_ni_pct       = p["acq_ni"] / (p["acq_ni"] + p["tgt_ni"]) * 100 if (p["acq_ni"] + p["tgt_ni"]) > 0 else 0
    tgt_ni_pct       = p["tgt_ni"] / (p["acq_ni"] + p["tgt_ni"]) * 100 if (p["acq_ni"] + p["tgt_ni"]) > 0 else 0
    acq_ebitda_pct   = (p["acq_revenue"] * p.get("acq_ebitda_margin",20)/100) / (p["acq_revenue"]*p.get("acq_ebitda_margin",20)/100 + tgt_ebitda) * 100 if (p["acq_revenue"]*p.get("acq_ebitda_margin",20)/100 + tgt_ebitda) > 0 else 0
    tgt_ebitda_pct   = 100 - acq_ebitda_pct
    acq_ownership    = p["acq_shares"] / combined_shares * 100 if combined_shares > 0 else 100
    tgt_ownership    = new_shares     / combined_shares * 100 if combined_shares > 0 else 0

    # ── 13. Interest coverage ───────────────────────────────────────────
    combined_ebitda      = p["acq_revenue"]*p.get("acq_ebitda_margin",20)/100 + tgt_ebitda + p["cost_synergies"]
    interest_coverage    = combined_ebitda / interest_expense if interest_expense > 0 else None

    return dict(
        # Transaction
        tgt_mktcap=tgt_mktcap, offer_per_share=offer_per_share,
        deal_value=deal_value, premium_pct=p["premium_pct"],
        cash_portion=cash_portion, stock_portion=stock_portion,
        new_shares=new_shares, exchange_ratio=exchange_ratio,
        combined_shares=combined_shares,
        # Income bridge
        acq_ni=p["acq_ni"], tgt_ni=p["tgt_ni"],
        at_synergies=at_synergies, gross_synergies=gross_synergies,
        total_financing_cost_at=total_financing_cost_at,
        at_interest=at_interest, at_opp_cost=at_opp_cost,
        at_ppa_da=at_ppa_da,
        interest_expense=interest_expense,
        # EPS
        standalone_eps=standalone_eps, proforma_eps=proforma_eps,
        proforma_ni=proforma_ni, ad_pct=ad_pct,
        is_accretive=(ad_pct >= 0),
        # PPA
        goodwill=goodwill, intangibles_valued=intangibles_valued,
        intangible_da=p["intangible_da"],
        # Break-even
        breakeven_pretax=breakeven_pretax,
        # Contribution
        acq_rev_pct=acq_rev_pct, tgt_rev_pct=tgt_rev_pct,
        acq_ni_pct=acq_ni_pct,   tgt_ni_pct=tgt_ni_pct,
        acq_ebitda_pct=acq_ebitda_pct, tgt_ebitda_pct=tgt_ebitda_pct,
        acq_ownership=acq_ownership,  tgt_ownership=tgt_ownership,
        # Combined P&L
        combined_rev=combined_rev,
        combined_ebitda=combined_ebitda,
        tgt_ebitda=tgt_ebitda,
        # Multiples
        ev_revenue=ev_revenue, ev_ebitda=ev_ebitda, pe_paid=pe_paid,
        # Credit
        interest_coverage=interest_coverage,
    )


def sensitivity_grid(p: dict):
    """A/D % table: rows = synergy level (% of deal value), cols = premium %."""
    base_syn   = p["revenue_synergies"] + p["cost_synergies"]
    base_prem  = p["premium_pct"]
    syn_mults  = [0.0, 0.5, 1.0, 1.5, 2.0]       # 0x to 2x base synergies
    premiums   = [round(base_prem + d, 0) for d in (-10, -5, 0, 5, 10)]

    ad_data   = {}
    moic_data = {}
    for prem in premiums:
        ads = []
        for sm in syn_mults:
            pp = {**p,
                  "premium_pct":        max(0.0, prem),
                  "revenue_synergies":  p["revenue_synergies"] * sm,
                  "cost_synergies":     p["cost_synergies"]    * sm}
            r  = run_ma_model(pp)
            ads.append(r["ad_pct"])
        col = f"{prem:.0f}% prem"
        ad_data[col] = ads

    idx = [f"{s:.1f}x synergies" for s in syn_mults]
    return pd.DataFrame(ad_data, index=idx)


# ═══════════════════════════════════════════════════════════════════════════
# ── DEALS DATABASE ────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

DEALS = {
    "HDFC Bank + HDFC Ltd": {
        "flag": "🏦", "year": "2023",
        "type": "All-Stock · Banking sector · Reverse merger",
        "desc": "HDFC Ltd (mortgage leader) merged INTO HDFC Bank creating India's largest private bank by assets. Exchange ratio: 42 HDFC Bank shares per 25 HDFC shares (1.68x).",
        "thesis": "Strategic rationale: HDFC Bank gains direct access to HDFC's ₹7 lakh Cr mortgage book, low-cost long-tenure deposits, and cross-sell opportunity across 8 Cr customers. Deal removes double-counting of regulatory capital and allows unified balance sheet management.",
        "tags": ["All-stock", "Financial services", "India's largest merger"],
        # Acquiror — HDFC Bank
        "acq_name": "HDFC Bank", "acq_ticker": "HDFCBANK.NS",
        "acq_revenue": 186000.0, "acq_ebitda_margin": 32.0,
        "acq_ni": 36000.0, "acq_shares": 561.0,
        "acq_share_price": 1550.0, "acq_eps": 64.2, "acq_tax_rate": 25.17,
        # Target — HDFC Ltd
        "tgt_name": "HDFC Ltd", "tgt_ticker": "HDFC.NS",
        "tgt_revenue": 58000.0, "tgt_ebitda_margin": 35.0,
        "tgt_ni": 13000.0, "tgt_shares": 181.0,
        "tgt_share_price": 2520.0, "tgt_eps": 71.8,
        "tgt_net_assets": 140000.0,
        # Deal
        "premium_pct": 3.3, "cash_pct": 0.0, "stock_pct": 100.0,
        "debt_raised": 0.0, "debt_rate": 9.0, "cash_from_balance_sheet": 0.0,
        # Synergies
        "revenue_synergies": 4000.0, "cost_synergies": 2500.0,
        "integration_costs": 1500.0, "intangible_da": 2000.0,
    },

    "HUL + GSK Consumer Healthcare": {
        "flag": "🧃", "year": "2020",
        "type": "All-Stock · FMCG · Brand acquisition",
        "desc": "Hindustan Unilever acquired GSK Consumer Healthcare India, obtaining the Horlicks and Boost brands. HUL issued new shares to GSK PLC in exchange. India's largest FMCG acquisition.",
        "thesis": "HUL gains dominant position in Health Food Drinks category (Horlicks has 46% market share), GSK's distribution in rural pharmacy/chemist channels, and cross-sell potential through HUL's 3.5M retail touch points.",
        "tags": ["All-stock", "FMCG", "Brand acquisition"],
        "acq_name": "HUL", "acq_ticker": "HINDUNILVR.NS",
        "acq_revenue": 38000.0, "acq_ebitda_margin": 24.0,
        "acq_ni": 6700.0, "acq_shares": 235.0,
        "acq_share_price": 2300.0, "acq_eps": 28.5, "acq_tax_rate": 25.17,
        "tgt_name": "GSK Consumer Healthcare India", "tgt_ticker": "GSKCONS.NS",
        "tgt_revenue": 4800.0, "tgt_ebitda_margin": 20.0,
        "tgt_ni": 680.0, "tgt_shares": 42.0,
        "tgt_share_price": 7200.0, "tgt_eps": 16.2,
        "tgt_net_assets": 2800.0,
        "premium_pct": 10.0, "cash_pct": 0.0, "stock_pct": 100.0,
        "debt_raised": 0.0, "debt_rate": 8.0, "cash_from_balance_sheet": 0.0,
        "revenue_synergies": 300.0, "cost_synergies": 400.0,
        "integration_costs": 200.0, "intangible_da": 900.0,
    },

    "Tata Steel + Bhushan Steel": {
        "flag": "⚙️", "year": "2018",
        "type": "All-Cash · IBC Resolution · Distressed",
        "desc": "Tata Steel acquired Bhushan Steel (India's 3rd largest steel producer) under the Insolvency & Bankruptcy Code for ₹35,200 Cr. Largest IBC resolution in Indian history at the time.",
        "thesis": "Bhushan's 5.6 MTPA capacity at Odisha (proximity to raw materials) adds scale to Tata Steel India at a price below replacement cost (₹6,300/tonne vs ₹15,000+ greenfield). Operational turnaround thesis: reduce COGS, fix working capital cycle, leverage Tata brand with automotive clients.",
        "tags": ["All-cash", "IBC / Distressed", "Steel sector"],
        "acq_name": "Tata Steel", "acq_ticker": "TATASTEEL.NS",
        "acq_revenue": 58000.0, "acq_ebitda_margin": 16.0,
        "acq_ni": 4200.0, "acq_shares": 115.0,
        "acq_share_price": 540.0, "acq_eps": 36.5, "acq_tax_rate": 25.17,
        "tgt_name": "Bhushan Steel", "tgt_ticker": None,
        "tgt_revenue": 18000.0, "tgt_ebitda_margin": 14.0,
        "tgt_ni": 800.0,    # post-turnaround normalised NI
        "tgt_shares": 0.0,  # delisted
        "tgt_share_price": 0.0, "tgt_eps": 0.0,
        "tgt_net_assets": 15000.0,
        "premium_pct": 0.0, "cash_pct": 100.0, "stock_pct": 0.0,
        "debt_raised": 35200.0, "debt_rate": 9.0, "cash_from_balance_sheet": 0.0,
        "revenue_synergies": 500.0, "cost_synergies": 2500.0,
        "integration_costs": 1000.0, "intangible_da": 500.0,
    },

    "Sun Pharma + Ranbaxy": {
        "flag": "💊", "year": "2015",
        "type": "All-Stock · Pharma · Loss-making target",
        "desc": "Sun Pharma acquired Ranbaxy Laboratories (then under US FDA import alert) in an all-stock deal. Exchange ratio: 0.8 Sun Pharma shares per Ranbaxy share. Created India's largest pharma company.",
        "thesis": "Ranbaxy's geographies (US generics, emerging markets, 46 countries) and manufacturing facilities at a distressed price. Sun's operational track record (has turned around 3 acquisitions before) and FDA remediation capability. Long-term: combined entity becomes top-5 global generic pharma.",
        "tags": ["All-stock", "Pharmaceuticals", "Distressed target"],
        "acq_name": "Sun Pharma", "acq_ticker": "SUNPHARMA.NS",
        "acq_revenue": 17000.0, "acq_ebitda_margin": 38.0,
        "acq_ni": 4500.0, "acq_shares": 240.0,
        "acq_share_price": 1050.0, "acq_eps": 18.75, "acq_tax_rate": 25.17,
        "tgt_name": "Ranbaxy", "tgt_ticker": None,
        "tgt_revenue": 8400.0, "tgt_ebitda_margin": 8.0,
        "tgt_ni": -1200.0,   # loss-making at deal close (FDA issues)
        "tgt_shares": 42.2, "tgt_share_price": 500.0, "tgt_eps": -2.84,
        "tgt_net_assets": 8000.0,
        "premium_pct": 68.0, "cash_pct": 0.0, "stock_pct": 100.0,
        "debt_raised": 0.0, "debt_rate": 9.0, "cash_from_balance_sheet": 0.0,
        "revenue_synergies": 2000.0, "cost_synergies": 1500.0,
        "integration_costs": 2000.0, "intangible_da": 1500.0,
    },

    "L&T + Mindtree": {
        "flag": "💻", "year": "2019",
        "type": "All-Cash · Hostile · IT sector",
        "desc": "L&T acquired Mindtree in India's first hostile corporate takeover — buying shares from Café Coffee Day founder V.G. Siddhartha, then launching an open offer, over strong resistance from Mindtree's founders.",
        "thesis": "L&T Technology Services and Mindtree combined create a ₹15,000 Cr+ IT services entity. Cross-sell to L&T's global engineering clients, avoid talent exodus through retention plan, leverage Mindtree's digital transformation capabilities for L&T's infra clients.",
        "tags": ["All-cash", "Hostile takeover", "IT services"],
        "acq_name": "L&T", "acq_ticker": "LT.NS",
        "acq_revenue": 125000.0, "acq_ebitda_margin": 11.0,
        "acq_ni": 5200.0, "acq_shares": 140.0,
        "acq_share_price": 1350.0, "acq_eps": 37.1, "acq_tax_rate": 25.17,
        "tgt_name": "Mindtree", "tgt_ticker": "MINDTREE.NS",
        "tgt_revenue": 7440.0, "tgt_ebitda_margin": 16.0,
        "tgt_ni": 780.0, "tgt_shares": 16.5,
        "tgt_share_price": 960.0, "tgt_eps": 47.3,
        "tgt_net_assets": 4200.0,
        "premium_pct": 2.1, "cash_pct": 100.0, "stock_pct": 0.0,
        "debt_raised": 16170.0, "debt_rate": 8.5, "cash_from_balance_sheet": 0.0,
        "revenue_synergies": 500.0, "cost_synergies": 400.0,
        "integration_costs": 300.0, "intangible_da": 600.0,
    },
}


# ═══════════════════════════════════════════════════════════════════════════
# ── YFINANCE HELPERS ──────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_stock_data(ticker: str) -> dict:
    try:
        t    = yf.Ticker(ticker)
        info = t.info
        fin  = t.financials
        price   = info.get("currentPrice") or info.get("regularMarketPrice", 0)
        shares  = (info.get("sharesOutstanding") or 0) / 1e7   # → Crores
        eps     = info.get("trailingEps", 0)
        pe      = info.get("trailingPE", 0)
        ni, rev = None, None
        if fin is not None and not fin.empty:
            rev = fin.loc["Total Revenue"].iloc[0] / 1e7 if "Total Revenue" in fin.index else None
            ni  = fin.loc["Net Income"].iloc[0]    / 1e7 if "Net Income"    in fin.index else None
        return {
            "price":  round(price, 2),
            "shares": round(shares, 2),
            "eps":    round(eps, 2),
            "pe":     round(pe, 1) if pe else None,
            "revenue": round(rev, 0) if rev else None,
            "net_income": round(ni, 0) if ni else None,
        }
    except Exception:
        return {}


# ═══════════════════════════════════════════════════════════════════════════
# ── CHART FACTORIES ───────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

_DARK = dict(plot_bgcolor="#0a0a0a", paper_bgcolor="#0a0a0a",
             font=dict(color="#94a3b8", size=11))
_GRID = dict(gridcolor="#1a1a1a", zerolinecolor="#222")
_MARG = dict(l=8, r=8, t=40, b=8)

GREEN = "#22c55e"; RED = "#ef4444"; BLUE = "#3b82f6"
AMBER = "#f59e0b"; PURPLE = "#8b5cf6"


def fig_ad_waterfall(r: dict, acq_name: str, tgt_name: str) -> go.Figure:
    """EPS bridge: standalone → pro-forma."""
    items  = ["Acquiror EPS", "Target NI", "Synergies (AT)",
              "Financing cost", "PPA D&A", "Pro-forma EPS"]
    delta  = [
        r["standalone_eps"],
        r["tgt_ni"] / r["combined_shares"],
        r["at_synergies"] / r["combined_shares"],
        -r["total_financing_cost_at"] / r["combined_shares"],
        -r["at_ppa_da"] / r["combined_shares"],
        None
    ]
    colors = [BLUE, GREEN if r["tgt_ni"] >= 0 else RED,
              GREEN, RED, RED, GREEN if r["is_accretive"] else RED]
    measure = ["absolute","relative","relative","relative","relative","total"]

    fig = go.Figure(go.Waterfall(
        orientation="v", measure=measure, x=items, y=delta,
        text=[f"₹{v:.2f}" if v is not None else f"₹{r['proforma_eps']:.2f}" for v in delta],
        totals=dict(marker_color=GREEN if r["is_accretive"] else RED),
        increasing=dict(marker_color=GREEN),
        decreasing=dict(marker_color=RED),
        connector=dict(line=dict(color="#222", width=1)),
    ))
    fig.update_layout(title="EPS bridge — acquiror standalone → pro-forma",
                      xaxis=dict(**_GRID), yaxis=dict(title="₹ per share", **_GRID),
                      margin=_MARG, height=320, **_DARK)
    return fig


def fig_combined_pl(r: dict, p: dict) -> go.Figure:
    """Stacked bar: acquiror + target revenue/EBITDA/NI."""
    cats   = ["Revenue", "EBITDA", "Net Income"]
    acq_v  = [p["acq_revenue"],
               p["acq_revenue"] * p.get("acq_ebitda_margin", 20) / 100,
               p["acq_ni"]]
    tgt_v  = [p["tgt_revenue"],
               r["tgt_ebitda"],
               p["tgt_ni"]]
    syn_v  = [p["revenue_synergies"],
               p["cost_synergies"],
               r["at_synergies"]]

    fig = go.Figure()
    for name, vals, col in [(p.get("acq_name","Acquiror"), acq_v, BLUE),
                             (p.get("tgt_name","Target"),  tgt_v, PURPLE),
                             ("Synergies", syn_v, GREEN)]:
        fig.add_trace(go.Bar(name=name, x=cats, y=vals,
                             marker_color=col, marker_line_width=0))
    fig.update_layout(barmode="stack", title="Combined P&L build-up (₹ Cr)",
                      xaxis=dict(**_GRID), yaxis=dict(**_GRID),
                      legend=dict(bgcolor="#111", bordercolor="#222"),
                      margin=_MARG, height=300, **_DARK)
    return fig


def fig_contribution(r: dict, p: dict) -> go.Figure:
    """Horizontal bar: contribution % vs ownership %."""
    cats   = ["Revenue", "EBITDA", "Net Income", "Ownership %"]
    acq_c  = [r["acq_rev_pct"], r["acq_ebitda_pct"],
               max(0, r["acq_ni_pct"]), r["acq_ownership"]]
    tgt_c  = [r["tgt_rev_pct"], r["tgt_ebitda_pct"],
               max(0, r["tgt_ni_pct"]), r["tgt_ownership"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(name=p.get("acq_name","Acquiror"),
                         y=cats, x=acq_c, orientation="h",
                         marker_color=BLUE, marker_line_width=0))
    fig.add_trace(go.Bar(name=p.get("tgt_name","Target"),
                         y=cats, x=tgt_c, orientation="h",
                         marker_color=PURPLE, marker_line_width=0))
    fig.add_vline(x=50, line_dash="dash", line_color="rgba(255, 255, 255, 0.19)",
                  annotation_text="50%", annotation_font_size=10)
    fig.update_layout(barmode="stack",
                      title="Contribution analysis — who brings what?",
                      xaxis=dict(title="%", range=[0,100], **_GRID),
                      yaxis=dict(**_GRID),
                      legend=dict(bgcolor="#111", bordercolor="#222"),
                      margin=_MARG, height=280, **_DARK)
    return fig


def fig_ppa(r: dict) -> go.Figure:
    """Donut: deal value split — goodwill vs tangible vs intangibles."""
    tangible    = max(0, r["deal_value"] - r["goodwill"] - r["intangibles_valued"])
    fig = go.Figure(go.Pie(
        labels=["Tangible net assets", "Acquired intangibles", "Goodwill"],
        values=[tangible, r["intangibles_valued"], r["goodwill"]],
        hole=0.55,
        marker_colors=[GREEN, AMBER, RED],
        textinfo="label+percent",
        textfont_size=10,
    ))
    fig.update_layout(title="Purchase price allocation (PPA)",
                      margin=_MARG, height=300,
                      legend=dict(bgcolor="#111", bordercolor="#222"),
                      **_DARK)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# ── SENSITIVITY TABLE RENDERER ───────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def _ad_color(v: float) -> str:
    if np.isnan(v):   return "background:#111;color:#444"
    if v >= 5.0:      return "background:#14532d;color:#86efac"
    if v >= 1.0:      return "background:#166534;color:#bbf7d0"
    if v >= -2.0:     return "background:#713f12;color:#fde68a"
    return               "background:#450a0a;color:#fca5a5"

def render_sensitivity(df: pd.DataFrame, p: dict):
    st.markdown("""
    <div class="chart-explain">
    <b>How to read this sensitivity table:</b><br>
    Rows = synergy multiple of your base-case synergy assumptions (0x = no synergies, 1x = base case, 2x = bull case).
    Columns = deal premium above target's market price.
    Each cell shows the <b>accretion / dilution %</b> — positive = accretive, negative = dilutive.<br><br>
    <b>Colour guide:</b> 🟢 ≥5% accretive (deal clearly creates EPS value)
    · 🟡 0–5% (marginally accretive — market will ask hard questions)
    · 🟠 0 to −2% (marginally dilutive — needs synergy story)
    · 🔴 &lt;−2% (significantly dilutive — board needs strong strategic rationale)<br><br>
    The cell where your base-case synergy (1x) and base-case premium intersect is your central scenario.
    Investment banks present this table to the board before every deal vote.
    </div>
    """, unsafe_allow_html=True)

    cols    = list(df.columns)
    header  = "<tr><th style='color:#475569;padding:4px 10px;text-align:left'>Synergy / Premium →</th>"
    for c in cols:
        header += f"<th style='color:#475569;padding:4px 10px'>{c}</th>"
    header += "</tr>"
    rows_html = ""
    for idx_label, row in df.iterrows():
        cells = f"<td style='color:#64748b;font-size:11px;padding:4px 10px'>{idx_label}</td>"
        for c in cols:
            v   = row[c]; sty = _ad_color(v)
            txt = f"{v:+.1f}%" if not np.isnan(v) else "—"
            cells += f"<td style='{sty};padding:5px 12px;border-radius:4px'>{txt}</td>"
        rows_html += f"<tr>{cells}</tr>"

    html = (f"<table style='border-collapse:separate;border-spacing:3px;width:100%'>"
            f"<thead>{header}</thead><tbody>{rows_html}</tbody></table>")
    st.markdown(html, unsafe_allow_html=True)
    st.caption(f"Base synergies: Rev ₹{p['revenue_synergies']:,.0f} Cr + Cost ₹{p['cost_synergies']:,.0f} Cr = "
               f"₹{p['revenue_synergies']+p['cost_synergies']:,.0f} Cr · "
               f"Base premium: {p['premium_pct']:.1f}%")


# ═══════════════════════════════════════════════════════════════════════════
# ── INPUT EXPLANATIONS ────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def _expl(title: str, what: str, why: str, formula: str, bench: str = ""):
    bench_line = f"<li><b>Benchmarks:</b> {bench}</li>" if bench else ""
    st.markdown(f"""
    <div class="explain-box">
      <b>What is {title}?</b><br>{what}<br><br>
      <b>Why it matters:</b><br>{why}<br><br>
      <b>Formula / Excel:</b><br>
      <span class="calc">{formula}</span>
      <ul>{bench_line}</ul>
    </div>""", unsafe_allow_html=True)


EXPLANATIONS = {
    "premium_pct": (
        "Deal Premium",
        "The percentage above the target's current share price that the acquiror offers. "
        "It compensates target shareholders for giving up control and future upside.",
        "Premium is the single biggest driver of whether a deal is accretive or dilutive. "
        "A 1% increase in premium on a large deal can swing EPS by 2–4%. Boards debate "
        "the premium intensely because overpaying destroys acquiror shareholder value.",
        "Premium % = (Offer Price − Target Market Price) ÷ Target Market Price × 100. "
        "In Excel: =(offer_price - mkt_price)/mkt_price*100",
        "Indian M&A: 10–30% for friendly deals. Hostile: 20–50%. IBC/distressed: 0–5%."
    ),
    "cash_pct": (
        "Cash Consideration %",
        "The portion of the deal price paid in cash. The remaining % is paid in acquiror "
        "shares (stock consideration). Most large deals are a mix of both.",
        "Cash deals are EPS-neutral on the share count side but create interest expense "
        "(debt financing). Stock deals avoid interest but dilute existing shareholders "
        "by issuing new shares. The mix determines which drag dominates.",
        "Cash portion = Deal Value × Cash% / 100. Funded by: debt raised + cash on B/S. "
        "In Excel: =deal_value * cash_pct/100",
        "Indian large-cap: mostly all-stock (avoids cash drain). Mid-market: often cash. "
        "PE-backed: cash. IBC: 100% cash."
    ),
    "revenue_synergies": (
        "Revenue Synergies",
        "Incremental revenue the combined entity generates that neither company could "
        "achieve standalone — e.g., cross-selling products, entering new geographies, "
        "or accessing each other's customer base.",
        "Revenue synergies flow directly to EBITDA and then (after-tax) to net income, "
        "improving EPS. However, they are the hardest to achieve and most commonly "
        "overestimated. Markets discount revenue synergy claims heavily.",
        "After-tax contribution = Revenue synergies × EBITDA margin × (1 − tax rate). "
        "In Excel: =rev_syn * ebitda_margin * (1-tax_rate)",
        "Best practice: assume revenue synergies = 0 in base case. Only include if "
        "a named contract or distribution agreement is identified."
    ),
    "cost_synergies": (
        "Cost Synergies",
        "Operational savings from combining two companies: eliminating duplicate functions "
        "(two HR depts, two CFO offices), procurement scale (buying inputs for both), "
        "facility rationalisation, and technology consolidation.",
        "Cost synergies directly increase EBITDA and net income. They are more reliable "
        "than revenue synergies and are what investment banks put in the base-case. "
        "Every ₹100 Cr of cost synergies adds ~₹74.8 Cr to net income at 25.17% tax.",
        "After-tax contribution = Cost synergies × (1 − tax rate). "
        "In Excel: =cost_syn*(1-tax_rate)",
        "Typical cost synergy = 2–5% of combined cost base. Large mergers (banking): "
        "10–15%. IT sector: primarily people cost rationalisation."
    ),
    "intangible_da": (
        "PPA D&A (Intangible Amortisation)",
        "When a company acquires another, it must allocate the purchase price to the "
        "fair value of all identifiable assets — including intangibles like brands, "
        "customer relationships, patents, and technology. These intangibles are then "
        "amortised (written down) over their useful life, creating a non-cash charge "
        "that reduces reported net income.",
        "PPA D&A is one of the most misunderstood items in M&A. It reduces GAAP EPS "
        "but is non-cash — the company still generates the same FCF. Many analysts "
        "present 'cash EPS' excluding PPA D&A to show the true economic earnings.",
        "Intangible value = Deal price − Tangible net assets − Goodwill. "
        "Annual D&A = Intangible value ÷ Useful life (typically 7–15 yrs). "
        "After-tax impact = PPA D&A × (1 − tax rate). "
        "In Excel: =intangible_value/useful_life*(1-tax_rate)",
        "Software/brand acquisitions: PPA D&A often 3–6% of deal value per year. "
        "Steel/manufacturing: minimal (most assets are PP&E, not intangibles)."
    ),
    "debt_raised": (
        "Debt Raised for Acquisition",
        "Cash raised from banks or bond markets specifically to fund the cash portion "
        "of the acquisition consideration. This is acquisition financing — separate "
        "from the company's existing operational debt.",
        "Acquisition debt creates an interest expense that reduces pro-forma net income "
        "every year until repaid. It makes the deal more likely to be dilutive in the "
        "short term. Lenders assess affordability based on: Combined EBITDA ÷ Total "
        "Debt (leverage ratio) and EBITDA ÷ Interest (coverage ratio).",
        "Interest expense = Debt raised × Interest rate. "
        "After-tax cost = Interest × (1 − tax rate). "
        "In Excel: =debt*rate*(1-tax_rate)",
        "Indian acquisition debt: 8–10% for IG-rated acquirors. 10–13% for sub-IG. "
        "Lenders want leverage ≤3.5–4.0x EBITDA post-acquisition."
    ),
    "tgt_net_assets": (
        "Target Net Assets (Book Value)",
        "The book value of net assets of the target company: Total Assets − Total "
        "Liabilities. Also called shareholders' equity or book equity. This is what "
        "you actually get in terms of balance sheet value when you buy the company.",
        "Net assets determine how much goodwill is created: Goodwill = Deal Price − "
        "Net Assets. Goodwill is not amortised (under Ind AS) but must be tested for "
        "impairment annually. A large goodwill balance signals a high premium and "
        "heavy reliance on future synergies to justify the price.",
        "Net assets = Shareholders' equity from balance sheet. "
        "Goodwill = Deal value − Fair value of net assets. "
        "In Excel: =deal_value - fair_net_assets",
        "P/B (price to book) = Deal value ÷ Net assets. "
        "Indian banking deals: P/B 2–4x. IT: P/B 5–15x. Distressed IBC: P/B ~2–3x."
    ),
}


# ═══════════════════════════════════════════════════════════════════════════
# ── ASSUMPTIONS PANEL ────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def assumptions_panel(d: dict, kp: str) -> dict:
    show_exp = st.toggle("Show explanations for every input", value=False,
                         key=f"{kp}_exp")

    def _maybe_exp(key):
        if show_exp and key in EXPLANATIONS:
            e = EXPLANATIONS[key]
            _expl(e[0], e[1], e[2], e[3], e[4] if len(e) > 4 else "")

    with st.expander("⚙️  Deal assumptions", expanded=True):

        # ── Deal structure ────────────────────────────────────────────
        st.markdown('<p class="sec">Deal structure</p>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        prem   = c1.number_input("Deal premium (%)",
                                  value=float(d["premium_pct"]),
                                  min_value=-20.0, max_value=200.0, step=1.0, key=f"{kp}_pr")
        cash_p = c2.number_input("Cash consideration (%)",
                                  value=float(d["cash_pct"]),
                                  min_value=0.0, max_value=100.0, step=5.0, key=f"{kp}_cp")
        stk_p  = c3.number_input("Stock consideration (%)",
                                  value=float(d["stock_pct"]),
                                  min_value=0.0, max_value=100.0, step=5.0, key=f"{kp}_sp")
        _maybe_exp("premium_pct"); _maybe_exp("cash_pct")

        c1, c2, c3 = st.columns(3)
        debt   = c1.number_input("Debt raised (₹ Cr)",
                                  value=float(d["debt_raised"]),
                                  min_value=0.0, step=100.0, key=f"{kp}_dr")
        d_rate = c2.number_input("Debt rate (%)",
                                  value=float(d["debt_rate"]),
                                  min_value=3.0, max_value=20.0, step=0.25, key=f"{kp}_drt")
        cash_bs= c3.number_input("Cash used from B/S (₹ Cr)",
                                  value=float(d["cash_from_balance_sheet"]),
                                  min_value=0.0, step=100.0, key=f"{kp}_cbs")
        _maybe_exp("debt_raised")

        # ── Synergies ─────────────────────────────────────────────────
        st.markdown('<p class="sec">Synergies & integration</p>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        rev_syn  = c1.number_input("Revenue synergies (₹ Cr/yr)",
                                    value=float(d["revenue_synergies"]),
                                    min_value=0.0, step=50.0, key=f"{kp}_rs")
        cost_syn = c2.number_input("Cost synergies (₹ Cr/yr)",
                                    value=float(d["cost_synergies"]),
                                    min_value=0.0, step=50.0, key=f"{kp}_cs")
        int_cost = c3.number_input("Integration costs (₹ Cr one-time)",
                                    value=float(d["integration_costs"]),
                                    min_value=0.0, step=50.0, key=f"{kp}_ic")
        _maybe_exp("revenue_synergies"); _maybe_exp("cost_synergies")

        # ── PPA ───────────────────────────────────────────────────────
        st.markdown('<p class="sec">Purchase price allocation</p>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        ppa_da     = c1.number_input("Intangible D&A (₹ Cr/yr)",
                                      value=float(d["intangible_da"]),
                                      min_value=0.0, step=50.0, key=f"{kp}_pda")
        net_assets = c2.number_input("Target net assets / book value (₹ Cr)",
                                      value=float(d["tgt_net_assets"]),
                                      min_value=0.0, step=500.0, key=f"{kp}_na")
        _maybe_exp("intangible_da"); _maybe_exp("tgt_net_assets")

    return dict(
        premium_pct=prem, cash_pct=cash_p, stock_pct=stk_p,
        debt_raised=debt, debt_rate=d_rate,
        cash_from_balance_sheet=cash_bs,
        revenue_synergies=rev_syn, cost_synergies=cost_syn,
        integration_costs=int_cost,
        intangible_da=ppa_da, tgt_net_assets=net_assets,
    )


# ═══════════════════════════════════════════════════════════════════════════
# ── METRIC CARD ───────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def _mc(col, label, value, sub="", color="#f1f5f9"):
    col.markdown(
        f'<div class="metric-card">'
        f'<div class="m-label">{label}</div>'
        f'<div class="m-value" style="color:{color}">{value}</div>'
        f'<div class="m-sub">{sub}</div>'
        f'</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# ── CASE SUMMARY ─────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def render_case_summary(r: dict, p: dict, deal_name: str):
    ad   = r["ad_pct"]
    acq  = p.get("acq_name","Acquiror")
    tgt  = p.get("tgt_name","Target")

    # Verdict
    if ad >= 3:
        cls, icon, txt, col = "accretive","✅","ACCRETIVE — deal creates immediate EPS value", GREEN
    elif ad >= 0:
        cls, icon, txt, col = "accretive","🟡","MARGINALLY ACCRETIVE — synergies must materialise", AMBER
    elif ad >= -3:
        cls, icon, txt, col = "neutral","⚠️","MARGINALLY DILUTIVE — strong strategic rationale required", AMBER
    else:
        cls, icon, txt, col = "dilutive","❌","SIGNIFICANTLY DILUTIVE — board needs exceptional case", RED

    st.markdown(f"""
    <div class="{cls}">
      <div style="font-size:17px;font-weight:700;color:{col}">{icon} &nbsp; {txt}</div>
      <div style="font-size:12px;color:#94a3b8;margin-top:6px">
        {acq} acquires {tgt} · A/D: {ad:+.1f}% ·
        Deal value ₹{r['deal_value']:,.0f} Cr ·
        Premium {p['premium_pct']:.1f}% ·
        {'All-stock' if p['stock_pct']==100 else 'All-cash' if p['cash_pct']==100 else f"{p['cash_pct']:.0f}% cash / {p['stock_pct']:.0f}% stock"}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Deal narrative
    st.markdown("### Deal overview")
    consideration_desc = (
        "an all-stock transaction, with no cash changing hands"
        if p["stock_pct"] == 100
        else f"an all-cash acquisition funded with ₹{p['debt_raised']:,.0f} Cr of acquisition debt"
        if p["cash_pct"] == 100
        else f"a mixed consideration — {p['cash_pct']:.0f}% cash (₹{r['cash_portion']:,.0f} Cr) "
             f"and {p['stock_pct']:.0f}% stock (₹{r['stock_portion']:,.0f} Cr)"
    )

    exchange_desc = (
        f"Exchange ratio: **{r['exchange_ratio']:.4f}** {acq} shares per {tgt} share "
        f"(or equivalently, {tgt} shareholders receive ₹{r['offer_per_share']:,.1f} per share in {acq} stock)."
        if p["stock_pct"] > 0 else ""
    )

    st.markdown(f"""
    <div class="explain-box">
    <b>{acq} is acquiring {tgt}</b> at ₹{r['offer_per_share']:,.1f} per share —
    a premium of {p['premium_pct']:.1f}% over {tgt}'s pre-announcement price of
    ₹{p['tgt_share_price']:,.1f}. The total transaction value is <b>₹{r['deal_value']:,.0f} Cr</b>
    ({r['deal_value']/100000:.2f} lakh crore), structured as {consideration_desc}.<br><br>
    {exchange_desc}<br><br>
    The deal creates <b>₹{r['goodwill']:,.0f} Cr of goodwill</b> on {acq}'s balance sheet
    (deal value ₹{r['deal_value']:,.0f} Cr minus {tgt}'s book net assets ₹{p['tgt_net_assets']:,.0f} Cr).
    Annual PPA amortisation on acquired intangibles is ₹{p['intangible_da']:,.0f} Cr,
    reducing GAAP earnings by ₹{r['at_ppa_da']:,.0f} Cr after tax.
    </div>
    """, unsafe_allow_html=True)

    # Returns breakdown
    st.markdown("### Accretion / Dilution — what's driving it")
    total_impact = r["proforma_eps"] - r["standalone_eps"]
    components = [
        ("Target NI contribution",  r["tgt_ni"] / r["combined_shares"],          r["tgt_ni"] >= 0),
        ("After-tax synergies",     r["at_synergies"] / r["combined_shares"],     True),
        ("Financing cost (AT)",    -r["total_financing_cost_at"] / r["combined_shares"], False),
        ("PPA D&A (AT)",           -r["at_ppa_da"] / r["combined_shares"],        False),
        ("Share dilution effect",   (r["standalone_eps"] - r["proforma_eps"]) -   # residual
                                   (r["tgt_ni"] / r["combined_shares"] +
                                    r["at_synergies"] / r["combined_shares"] -
                                    r["total_financing_cost_at"] / r["combined_shares"] -
                                    r["at_ppa_da"] / r["combined_shares"]),       None),
    ]

    tgt_ni_note = "(positive — target is profitable)" if r["tgt_ni"] >= 0 else "(negative — target is loss-making; this is a drag on combined EPS)"
    fin_note    = "(zero — all-stock deal)" if p["cash_pct"] == 0 else ""
    dil_note    = (f"<li><b>Share dilution:</b> {r['new_shares']:.1f} Cr new shares issued "
                   f"— EPS denominator grew from {p['acq_shares']:.1f} to {r['combined_shares']:.1f} Cr shares</li>"
                   if p["stock_pct"] > 0 else "")
    st.markdown(
        f'<div class="explain-box">'
        f'Standalone {acq} EPS: <span class="calc">₹{r["standalone_eps"]:.2f}</span>'
        f' → Pro-forma EPS: <span class="calc">₹{r["proforma_eps"]:.2f}</span>'
        f' → Change: <span class="calc">{ad:+.1f}%</span><br><br>'
        f'<b>Bridge components (₹ per share):</b><ul>'
        f'<li><b>Target NI contribution:</b> ₹{r["tgt_ni"]:,.0f} Cr ÷ {r["combined_shares"]:.1f} Cr shares'
        f' = <b>₹{r["tgt_ni"]/r["combined_shares"]:+.2f}</b> per share {tgt_ni_note}</li>'
        f'<li><b>After-tax synergies:</b> ₹{p["revenue_synergies"]:,.0f}+{p["cost_synergies"]:,.0f} Cr gross'
        f' × {(1-p["acq_tax_rate"]/100):.4f} = ₹{r["at_synergies"]:,.0f} Cr AT'
        f' ÷ {r["combined_shares"]:.1f} Cr = <b>₹{r["at_synergies"]/r["combined_shares"]:+.2f}</b>/share</li>'
        f'<li><b>Financing cost:</b> ₹{r["interest_expense"]:,.0f} Cr interest AT'
        f' = <b>₹{-r["at_interest"]/r["combined_shares"]:.2f}</b>/share drag {fin_note}</li>'
        f'<li><b>PPA D&amp;A:</b> ₹{p["intangible_da"]:,.0f} Cr gross → ₹{r["at_ppa_da"]:,.0f} Cr AT'
        f' = <b>₹{-r["at_ppa_da"]/r["combined_shares"]:.2f}</b>/share drag</li>'
        f'{dil_note}</ul></div>',
        unsafe_allow_html=True)

    # Simpler narrative version
    st.markdown(f"""
    <div class="explain-box">
    <b>Plain-English bridge:</b><br>
    Start with {acq} standalone EPS of ₹{r['standalone_eps']:.2f}.
    Add {tgt}'s earnings contribution of ₹{r['tgt_ni']/r['combined_shares']:+.2f}/share
    {'(positive — target earns ₹' + f"{r['tgt_ni']:,.0f}" + ' Cr)'
     if r['tgt_ni'] >= 0
     else '(negative — target is loss-making, ₹' + f"{abs(r['tgt_ni']):,.0f}" + ' Cr loss)'}.
    Add ₹{r['at_synergies']/r['combined_shares']:+.2f}/share from synergies.
    Subtract ₹{r['total_financing_cost_at']/r['combined_shares']:.2f}/share of financing cost.
    Subtract ₹{r['at_ppa_da']/r['combined_shares']:.2f}/share of PPA D&A.
    Arrives at pro-forma EPS of <b>₹{r['proforma_eps']:.2f}</b> — a {ad:+.1f}% move.
    </div>
    """, unsafe_allow_html=True)

    # Risk flags
    st.markdown("### Risk assessment")
    risks = []

    # Goodwill risk
    gw_pct = r["goodwill"] / r["deal_value"] * 100 if r["deal_value"] > 0 else 0
    if gw_pct > 70:
        risks.append(("🔴 Very high goodwill",
                      f"₹{r['goodwill']:,.0f} Cr = {gw_pct:.0f}% of deal value. "
                      "This is almost entirely an intangible asset bet. "
                      "Any synergy shortfall triggers massive impairment charge."))
    elif gw_pct > 40:
        risks.append(("🟡 Elevated goodwill",
                      f"₹{r['goodwill']:,.0f} Cr = {gw_pct:.0f}% of deal price. "
                      "Acceptable but annual impairment testing will be rigorous."))
    else:
        risks.append(("🟢 Contained goodwill",
                      f"₹{r['goodwill']:,.0f} Cr = {gw_pct:.0f}% of deal — "
                      "strong tangible asset backing justifies the price."))

    # Break-even synergies
    syn_pct = r["breakeven_pretax"] / r["deal_value"] * 100 if r["deal_value"] > 0 else 0
    if r["breakeven_pretax"] == 0:
        risks.append(("🟢 Already accretive with zero synergies",
                      f"The deal is accretive even if not a single synergy materialises. "
                      "Target NI contribution alone justifies the deal."))
    elif syn_pct < 1.5:
        risks.append(("🟢 Low synergy bar",
                      f"Break-even synergies of ₹{r['breakeven_pretax']:,.0f} Cr = {syn_pct:.1f}% "
                      "of deal value — a very achievable hurdle."))
    elif syn_pct < 3.5:
        risks.append(("🟡 Moderate synergy bar",
                      f"Break-even synergies of ₹{r['breakeven_pretax']:,.0f} Cr = {syn_pct:.1f}% "
                      "of deal value — achievable but requires execution discipline."))
    else:
        risks.append(("🔴 High synergy dependency",
                      f"Break-even synergies of ₹{r['breakeven_pretax']:,.0f} Cr = {syn_pct:.1f}% "
                      "of deal value. Studies show 50-60% of M&A deals fail to deliver projected synergies."))

    # Dilution risk
    if r["new_shares"] > 0:
        dil_pct = r["new_shares"] / (p["acq_shares"] + r["new_shares"]) * 100
        if dil_pct > 20:
            risks.append(("🔴 Heavy shareholder dilution",
                          f"{dil_pct:.1f}% of combined shares are newly issued. "
                          "Existing {acq} shareholders own significantly less of the company."))
        elif dil_pct > 10:
            risks.append(("🟡 Moderate dilution",
                          f"{dil_pct:.1f}% new shares issued. Management must demonstrate "
                          "that the earnings accretion outweighs ownership dilution."))
        else:
            risks.append(("🟢 Minimal dilution",
                          f"Only {dil_pct:.1f}% new shares issued — de minimis impact on "
                          "existing shareholders."))

    # Leverage / interest coverage
    if r["interest_coverage"]:
        if r["interest_coverage"] < 2.0:
            risks.append(("🔴 Thin interest coverage",
                          f"Combined EBITDA ÷ Interest = {r['interest_coverage']:.1f}x. "
                          "Below 2.0x — lenders will demand covenants. One EBITDA miss = default risk."))
        elif r["interest_coverage"] < 4.0:
            risks.append(("🟡 Moderate interest coverage",
                          f"{r['interest_coverage']:.1f}x EBITDA/interest — acceptable "
                          "but limited buffer for downside scenarios."))
        else:
            risks.append(("🟢 Comfortable interest coverage",
                          f"{r['interest_coverage']:.1f}x EBITDA/interest — "
                          "ample headroom for debt service even in stress."))

    for flag, desc in risks:
        st.markdown(f"""
        <div style="background:#0d1117;border:1px solid #21262d;border-radius:6px;
                    padding:10px 14px;margin:5px 0;font-size:12px;color:#8b949e">
          <b style="color:#e6edf3">{flag}</b><br>{desc}
        </div>
        """, unsafe_allow_html=True)

    # Structuring suggestions
    st.markdown("### Structuring suggestions")
    sugg = []

    if ad < 0:
        sugg.append({
            "title": "Reduce the premium to improve A/D",
            "detail": f"Cutting the {p['premium_pct']:.1f}% premium by 5pp reduces deal value by "
                      f"₹{p['tgt_shares']*p['tgt_share_price']*0.05:,.0f} Cr, "
                      f"reducing goodwill, financing cost, and dilution simultaneously. "
                      f"Check the sensitivity table to see what premium makes the deal EPS-neutral."
        })
    if p["cash_pct"] > 50 and r["interest_coverage"] and r["interest_coverage"] < 3.5:
        sugg.append({
            "title": "Shift mix toward stock consideration",
            "detail": f"Converting {min(30, p['cash_pct']):.0f}% of consideration from cash to stock "
                      f"eliminates ₹{p['debt_raised']*0.3*p['debt_rate']/100:,.0f} Cr of annual interest, "
                      f"improving A/D by approximately "
                      f"{p['debt_raised']*0.3*p['debt_rate']/100*(1-p['acq_tax_rate']/100)/r['combined_shares']:.2f}/share."
        })
    if p["revenue_synergies"] > p["cost_synergies"] * 1.5:
        sugg.append({
            "title": "De-risk synergy assumptions",
            "detail": f"Your model relies heavily on revenue synergies (₹{p['revenue_synergies']:,.0f} Cr) "
                      f"which are notoriously difficult to achieve. Consider halving revenue synergies "
                      f"to ₹{p['revenue_synergies']/2:,.0f} Cr in the base case and treating the upside "
                      f"as a 'free option'. The deal must work on cost synergies alone."
        })
    if r["goodwill"] > r["deal_value"] * 0.6:
        sugg.append({
            "title": "Commission independent valuation of intangibles",
            "detail": f"With {gw_pct:.0f}% of deal value in goodwill, the price depends entirely on "
                      f"future earnings. An independent PPA study (Big 4 valuation team) will "
                      f"identify specific intangibles (brand, customer lists, technology) and "
                      f"reduce the unallocated goodwill — improving the deal's optics with the board."
        })

    sugg.append({
        "title": "Model a 3-year walk to full synergy realisation",
        "detail": f"Synergies are never achieved on Day 1. A standard assumption: "
                  f"Year 1: 25% of synergies, Year 2: 65%, Year 3: 100%. "
                  f"Your base case (₹{p['revenue_synergies']+p['cost_synergies']:,.0f} Cr) phases to "
                  f"₹{(p['revenue_synergies']+p['cost_synergies'])*0.25:,.0f} / "
                  f"₹{(p['revenue_synergies']+p['cost_synergies'])*0.65:,.0f} / "
                  f"₹{(p['revenue_synergies']+p['cost_synergies']):,.0f} Cr. "
                  f"Year 1 A/D will be more negative. Model this explicitly."
    })

    for s in sugg:
        st.markdown(f"""
        <div style="background:#0d1117;border-left:3px solid #388bfd;
                    border-radius:0 6px 6px 0;padding:10px 14px;margin:6px 0;
                    font-size:12px;color:#8b949e;line-height:1.6">
          <b style="color:#58a6ff">{s['title']}</b><br>{s['detail']}
        </div>
        """, unsafe_allow_html=True)

    # Summary table
    st.markdown("### Key metrics at a glance")
    rows = [
        ("Acquiror", p.get("acq_name"), ""),
        ("Target", p.get("tgt_name"), ""),
        ("Deal value", f"₹{r['deal_value']:,.0f} Cr", ""),
        ("Premium paid", f"{p['premium_pct']:.1f}%",
         "🔴" if p['premium_pct']>40 else "🟡" if p['premium_pct']>20 else "🟢"),
        ("Consideration", f"{p['cash_pct']:.0f}% cash / {p['stock_pct']:.0f}% stock",""),
        ("Exchange ratio",
         f"{r['exchange_ratio']:.4f}x" if p['stock_pct']>0 else "N/A (cash)",""),
        ("New shares issued",
         f"{r['new_shares']:.1f} Cr ({r['new_shares']/r['combined_shares']*100:.1f}%)"
         if p['stock_pct']>0 else "None",""),
        ("Goodwill created", f"₹{r['goodwill']:,.0f} Cr ({gw_pct:.0f}% of deal)",
         "🔴" if gw_pct>70 else "🟡" if gw_pct>40 else "🟢"),
        ("Acquiror standalone EPS", f"₹{r['standalone_eps']:.2f}",""),
        ("Pro-forma EPS", f"₹{r['proforma_eps']:.2f}",""),
        ("Accretion / Dilution", f"{ad:+.1f}%",
         "🟢" if ad>=3 else "🟡" if ad>=0 else "🟠" if ad>=-3 else "🔴"),
        ("Break-even synergies", f"₹{r['breakeven_pretax']:,.0f} Cr pre-tax",
         "🟢" if syn_pct<1.5 else "🟡" if syn_pct<3.5 else "🔴"),
    ]
    df_sum = pd.DataFrame(rows, columns=["Metric","Value","Flag"])
    st.dataframe(df_sum, hide_index=True, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# ── RESULTS RENDERER ─────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def render_results(r: dict, p: dict, deal_name: str):
    ad  = r["ad_pct"]
    col = GREEN if ad >= 0 else RED if ad < -3 else AMBER

    st.markdown("---")
    st.markdown(f"## Results — {deal_name}")

    c = st.columns(6)
    _mc(c[0], "A/D",       f"{ad:+.1f}%",
        "Accretive ✓" if ad >= 0 else "Dilutive ✗", col)
    _mc(c[1], "Pro-forma EPS", f"₹{r['proforma_eps']:.2f}",
        f"vs ₹{r['standalone_eps']:.2f} standalone")
    _mc(c[2], "Deal value", f"₹{r['deal_value']:,.0f} Cr",
        f"{p['premium_pct']:.1f}% prem")
    _mc(c[3], "Goodwill",  f"₹{r['goodwill']:,.0f} Cr",
        f"{r['goodwill']/r['deal_value']*100:.0f}% of deal" if r['deal_value'] > 0 else "")
    _mc(c[4], "Break-even syn.", f"₹{r['breakeven_pretax']:,.0f} Cr",
        "pre-tax annual")
    _mc(c[5], "New shares", f"{r['new_shares']:.1f} Cr",
        f"Exchange: {r['exchange_ratio']:.3f}x" if p['stock_pct'] > 0 else "Cash deal")

    st.markdown("<br>", unsafe_allow_html=True)

    tabs = st.tabs(["📋 Transaction",  "📈 Combined P&L", "⚡ Accretion/Dilution",
                    "🏗️ PPA & Goodwill","📊 Contribution", "🎯 Sensitivity",
                    "📖 Case Summary"])

    # ── Tab 0: Transaction overview ───────────────────────────────────
    with tabs[0]:
        st.markdown("""
        <div class="chart-explain">
        <b>What is the transaction overview?</b><br>
        This shows the mechanics of the deal itself — what was offered, how the consideration
        is split between cash and stock, and how the exchange ratio was set.
        It is the first page of any investment banking deal presentation.
        The exchange ratio (for stock deals) is the number of acquiror shares each target
        shareholder receives per target share held. It locks in the relative valuation
        at announcement but the actual value received fluctuates as the acquiror's stock moves.
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<p class="sec">Offer terms</p>', unsafe_allow_html=True)
            offer_df = pd.DataFrame({
                "Item": ["Target market cap", "Offer price per share",
                         "Premium paid", "Deal value (equity)",
                         "Exchange ratio", "New shares issued",
                         "Combined shares outstanding"],
                "Value": [
                    f"₹{r['tgt_mktcap']:,.0f} Cr",
                    f"₹{r['offer_per_share']:,.1f}",
                    f"{p['premium_pct']:.1f}%",
                    f"₹{r['deal_value']:,.0f} Cr",
                    f"{r['exchange_ratio']:.4f}x" if p['stock_pct'] > 0 else "N/A (cash)",
                    f"{r['new_shares']:.2f} Cr" if p['stock_pct'] > 0 else "None",
                    f"{r['combined_shares']:.2f} Cr",
                ],
                "Explanation": [
                    "Shares × market price — before premium",
                    "Market price × (1 + premium%)",
                    "Price paid above market",
                    "Offer price × target shares",
                    "Acq shares issued per tgt share",
                    "Stock portion ÷ acquiror price",
                    "Old + new shares",
                ],
            })
            st.dataframe(offer_df, hide_index=True, use_container_width=True)

        with c2:
            st.markdown('<p class="sec">Consideration structure</p>', unsafe_allow_html=True)
            cons_df = pd.DataFrame({
                "Tranche": ["Cash portion", "Stock portion", "Total consideration",
                            "Funded by: Debt raised", "Funded by: Balance sheet cash",
                            "Funded by: New shares"],
                "₹ Cr": [r['cash_portion'], r['stock_portion'], r['deal_value'],
                          p['debt_raised'], p['cash_from_balance_sheet'], r['stock_portion']],
                "%":    [f"{p['cash_pct']:.1f}%", f"{p['stock_pct']:.1f}%", "100%",
                          f"{p['debt_raised']/r['deal_value']*100:.1f}%" if r['deal_value']>0 else "—",
                          "—", f"{p['stock_pct']:.1f}%"],
            })
            cons_df["₹ Cr"] = cons_df["₹ Cr"].map("₹{:,.1f}".format)
            st.dataframe(cons_df, hide_index=True, use_container_width=True)

        st.markdown('<p class="sec">Implied deal multiples</p>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("EV / Revenue",  f"{r['ev_revenue']:.1f}x"  if r['ev_revenue'] else "—")
        m2.metric("EV / EBITDA",   f"{r['ev_ebitda']:.1f}x"   if r['ev_ebitda']  else "—")
        m3.metric("P/E paid",      f"{r['pe_paid']:.1f}x"     if r['pe_paid'] and r['pe_paid'] > 0 else "N/A (loss)")
        m4.metric("P/B (price/book)", f"{r['deal_value']/p['tgt_net_assets']:.1f}x" if p['tgt_net_assets'] > 0 else "—")

        st.markdown(f"""
        <div class="explain-box">
        <b>How to interpret deal multiples:</b>
        <ul>
        <li><b>EV/Revenue:</b> How many ₹ of deal value per ₹ of target revenue.
        High multiples ({r['ev_revenue']:.1f}x) signal acquiror is paying a premium
        for quality, growth, or brand — not just current earnings.</li>
        <li><b>EV/EBITDA:</b> The most important M&A multiple.
        {f"{r['ev_ebitda']:.1f}x" if r['ev_ebitda'] else "N/A"}
        vs typical Indian sector range.
        Above 20x = premium valuation requiring strong synergy/growth thesis.</li>
        <li><b>P/E paid:</b> Deal price ÷ target EPS. Compares to acquiror's own P/E of
        {p['acq_share_price']/p['acq_eps']:.1f}x.
        {'Acquiror P/E (' + str(f"{p['acq_share_price']/p['acq_eps']:.1f}x") + ') > P/E paid (' + str(f"{r['pe_paid']:.1f}x" if r['pe_paid'] and r['pe_paid'] > 0 else "N/A") + ') — tends to be accretive (cheaper target).'
         if r['pe_paid'] and r['pe_paid'] > 0 and p['acq_share_price']/p['acq_eps'] > r['pe_paid']
         else 'Acquiror paying a higher multiple than its own rating — tends to be dilutive without strong synergies.'}</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

    # ── Tab 1: Combined P&L ───────────────────────────────────────────
    with tabs[1]:
        st.markdown("""
        <div class="chart-explain">
        <b>How to read the combined P&L:</b><br>
        This builds up the pro-forma income statement: acquiror standalone + target standalone
        + synergies − financing costs − PPA D&A. Each line shows what changes and why.
        The key question: does the target's earnings power, combined with synergies,
        more than offset the cost of acquiring it (financing + dilution + PPA)?
        </div>
        """, unsafe_allow_html=True)

        acq_ebitda = p["acq_revenue"] * p.get("acq_ebitda_margin", 20) / 100
        pl = pd.DataFrame({
            "Line": [
                "Revenue",
                "EBITDA",
                "EBITDA margin %",
                "Interest expense (new)",
                "PPA D&A (intangibles)",
                "Net income",
                "EPS",
                "Shares outstanding (Cr)",
            ],
            p.get("acq_name","Acquiror"): [
                f"₹{p['acq_revenue']:,.0f} Cr",
                f"₹{acq_ebitda:,.0f} Cr",
                f"{p.get('acq_ebitda_margin',20):.1f}%",
                "—",
                "—",
                f"₹{p['acq_ni']:,.0f} Cr",
                f"₹{r['standalone_eps']:.2f}",
                f"{p['acq_shares']:.1f}",
            ],
            p.get("tgt_name","Target"): [
                f"₹{p['tgt_revenue']:,.0f} Cr",
                f"₹{r['tgt_ebitda']:,.0f} Cr",
                f"{p.get('tgt_ebitda_margin',15):.1f}%",
                "—", "—",
                f"₹{p['tgt_ni']:,.0f} Cr",
                f"₹{p['tgt_eps']:.2f}" if p['tgt_eps'] != 0 else "N/A",
                f"{p['tgt_shares']:.1f}" if p['tgt_shares'] > 0 else "N/A",
            ],
            "Adjustments": [
                f"+₹{p['revenue_synergies']:,.0f} Cr",
                f"+₹{p['cost_synergies']:,.0f} Cr",
                "—",
                f"-₹{r['interest_expense']:,.0f} Cr",
                f"-₹{p['intangible_da']:,.0f} Cr",
                "Net of all above",
                "—", "—",
            ],
            "Pro-forma combined": [
                f"₹{r['combined_rev'] + p['revenue_synergies']:,.0f} Cr",
                f"₹{r['combined_ebitda']:,.0f} Cr",
                f"{r['combined_ebitda']/(r['combined_rev']+p['revenue_synergies'])*100:.1f}%"
                if (r['combined_rev']+p['revenue_synergies']) > 0 else "—",
                f"₹{r['interest_expense']:,.0f} Cr",
                f"₹{p['intangible_da']:,.0f} Cr",
                f"₹{r['proforma_ni']:,.0f} Cr",
                f"₹{r['proforma_eps']:.2f}",
                f"{r['combined_shares']:.1f}",
            ],
        })
        st.dataframe(pl, hide_index=True, use_container_width=True)

        c1, c2 = st.columns(2)
        c1.plotly_chart(fig_combined_pl(r, p), use_container_width=True)

        with c2:
            st.markdown("""
            <div class="chart-explain">
            <b>Reading the stacked bars:</b><br>
            Blue = acquiror contribution. Purple = target contribution. Green = synergies on top.
            Compare bars across Revenue, EBITDA, and Net Income to see where the target is
            strong vs weak. A target with high revenue but low NI contribution suggests
            thin margins or high debt — a risk to model carefully.
            </div>""", unsafe_allow_html=True)

    # ── Tab 2: Accretion / Dilution ───────────────────────────────────
    with tabs[2]:
        st.markdown("""
        <div class="chart-explain">
        <b>What is accretion / dilution analysis?</b><br>
        A/D analysis answers the single most important M&A question boards ask:
        <i>"Does this deal make our earnings per share go up or down?"</i><br><br>
        <b>Accretive:</b> Pro-forma EPS &gt; Standalone EPS → deal immediately creates value for shareholders.<br>
        <b>Dilutive:</b> Pro-forma EPS &lt; Standalone EPS → deal reduces EPS, at least initially.
        A dilutive deal is not automatically bad — if synergies grow over time, it can become
        accretive. But the board must explain the strategic rationale convincingly.<br><br>
        <b>The EPS bridge</b> below breaks down every component of the EPS change so you can
        isolate which factor is helping or hurting returns.
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(
            fig_ad_waterfall(r, p.get("acq_name","Acquiror"), p.get("tgt_name","Target")),
            use_container_width=True
        )

        st.markdown(f"""
        <div class="explain-box">
        <b>Excel formula for A/D%:</b><br>
        <span class="calc">= (Pro-forma EPS − Standalone EPS) ÷ Standalone EPS × 100</span><br>
        <span class="calc">= (₹{r['proforma_eps']:.2f} − ₹{r['standalone_eps']:.2f}) ÷ ₹{r['standalone_eps']:.2f} × 100 = {ad:+.1f}%</span><br><br>
        <b>Pro-forma EPS Excel build:</b><br>
        <span class="calc">= (Acq NI + Tgt NI + Synergies×(1−Tax) − Debt×Rate×(1−Tax) − PPA_DA×(1−Tax)) ÷ Combined shares</span><br>
        <span class="calc">= (₹{p['acq_ni']:,.0f} + ₹{p['tgt_ni']:,.0f} + ₹{r['at_synergies']:,.0f} − ₹{r['at_interest']:,.0f} − ₹{r['at_ppa_da']:,.0f}) ÷ {r['combined_shares']:.1f}</span><br>
        <span class="calc">= ₹{r['proforma_ni']:,.1f} ÷ {r['combined_shares']:.1f} = ₹{r['proforma_eps']:.2f}</span>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        _mc(c1, "Target NI / share",
            f"₹{r['tgt_ni']/r['combined_shares']:+.2f}",
            "Key driver", GREEN if r["tgt_ni"] >= 0 else RED)
        _mc(c2, "Synergies / share",
            f"₹{r['at_synergies']/r['combined_shares']:+.2f}",
            "After-tax contribution", GREEN)
        _mc(c3, "All costs / share",
            f"₹{-(r['total_financing_cost_at']+r['at_ppa_da'])/r['combined_shares']:.2f}",
            "Financing + PPA", RED)

    # ── Tab 3: PPA & Goodwill ─────────────────────────────────────────
    with tabs[3]:
        st.markdown("""
        <div class="chart-explain">
        <b>What is Purchase Price Allocation (PPA)?</b><br>
        When you acquire a company, accounting standards (Ind AS 103, IFRS 3) require you
        to allocate every rupee of the purchase price to specific assets and liabilities
        at their fair value. After all identifiable assets are valued, whatever's left over
        is <b>goodwill</b>.<br><br>
        The allocation matters because: (1) tangible assets depreciate (cash flow impact),
        (2) intangible assets amortise (reduces GAAP earnings), and (3) goodwill does not
        amortise but must be tested for impairment annually — if the business underperforms,
        a goodwill write-off hits the P&L as a one-time charge.
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(fig_ppa(r), use_container_width=True)
        with c2:
            st.markdown('<p class="sec">PPA breakdown</p>', unsafe_allow_html=True)
            ppa_df = pd.DataFrame({
                "Item": ["Deal value (total consideration)",
                         "Less: Tangible net assets",
                         "Less: Identified intangibles",
                         "= Goodwill (residual)",
                         "Annual intangible amortisation",
                         "After-tax EPS impact of PPA D&A"],
                "₹ Crores": [
                    f"₹{r['deal_value']:,.0f}",
                    f"₹{max(0, p['tgt_net_assets'] - r['intangibles_valued']):,.0f}",
                    f"₹{r['intangibles_valued']:,.0f}",
                    f"₹{r['goodwill']:,.0f}",
                    f"₹{p['intangible_da']:,.0f} / yr",
                    f"₹{-r['at_ppa_da']/r['combined_shares']:.2f} / share",
                ],
                "Note": [
                    "= Offer price × target shares",
                    "From target balance sheet",
                    "Brand / IP / customer lists",
                    f"{r['goodwill']/r['deal_value']*100:.0f}% of deal value" if r['deal_value']>0 else "",
                    "Reduces GAAP earnings only",
                    "Non-cash — FCF unaffected",
                ],
            })
            st.dataframe(ppa_df, hide_index=True, use_container_width=True)

        st.markdown(f"""
        <div class="explain-box">
        <b>Goodwill formula in Excel:</b><br>
        <span class="calc">Goodwill = Deal Value − Fair Value of Net Assets</span><br>
        <span class="calc">= ₹{r['deal_value']:,.0f} Cr − ₹{p['tgt_net_assets']:,.0f} Cr = ₹{r['goodwill']:,.0f} Cr</span><br><br>
        <b>Annual intangible D&A in Excel:</b><br>
        <span class="calc">PPA D&A = Intangible Value ÷ Useful life = ₹{r['intangibles_valued']:,.0f} Cr ÷ 10 yrs ≈ ₹{p['intangible_da']:,.0f} Cr/yr</span><br><br>
        <b>After-tax EPS impact:</b><br>
        <span class="calc">= −PPA D&A × (1 − Tax rate) ÷ Combined shares</span><br>
        <span class="calc">= −₹{p['intangible_da']:,.0f} × {(1-p['acq_tax_rate']/100):.4f} ÷ {r['combined_shares']:.1f} Cr = ₹{-r['at_ppa_da']/r['combined_shares']:.2f}/share</span>
        </div>
        """, unsafe_allow_html=True)

    # ── Tab 4: Contribution analysis ─────────────────────────────────
    with tabs[4]:
        st.markdown("""
        <div class="chart-explain">
        <b>What is contribution analysis?</b><br>
        Contribution analysis asks: in the combined entity, what % of revenue / EBITDA /
        net income does each party bring — versus what % ownership they receive?<br><br>
        The key insight: in a stock deal, target shareholders receive ownership %
        equal to (new shares ÷ combined shares). If they contribute MORE than that %
        of earnings, the deal is value-accretive for the acquiror's shareholders.
        If they contribute LESS, the acquiror is overpaying. This is a quick sanity
        check that investment bankers run before any deal presentation.
        </div>
        """, unsafe_allow_html=True)

        st.plotly_chart(fig_contribution(r, p), use_container_width=True)

        contrib_df = pd.DataFrame({
            "Metric": ["Revenue", "EBITDA", "Net Income", "Ownership %"],
            p.get("acq_name","Acquiror"): [
                f"{r['acq_rev_pct']:.1f}%", f"{r['acq_ebitda_pct']:.1f}%",
                f"{max(0,r['acq_ni_pct']):.1f}%", f"{r['acq_ownership']:.1f}%"],
            p.get("tgt_name","Target"): [
                f"{r['tgt_rev_pct']:.1f}%", f"{r['tgt_ebitda_pct']:.1f}%",
                f"{max(0,r['tgt_ni_pct']):.1f}%", f"{r['tgt_ownership']:.1f}%"],
            "Interpretation": [
                "Revenue split before synergies",
                "EBITDA split before synergies",
                "NI split (loss = 0%)",
                "Ownership after deal (stock % only)",
            ],
        })
        st.dataframe(contrib_df, hide_index=True, use_container_width=True)

        if r["tgt_ownership"] > 0:
            ni_over_own = r["tgt_ni_pct"] - r["tgt_ownership"]
            st.markdown(f"""
            <div class="explain-box">
            <b>Contribution test:</b> {p.get("tgt_name","Target")} shareholders receive
            {r['tgt_ownership']:.1f}% ownership of the combined entity.
            They contribute {max(0,r['tgt_ni_pct']):.1f}% of pro-forma net income.
            {"<b>✓ Target contributes MORE earnings than ownership received</b> — deal is value-accretive on a contribution basis."
             if ni_over_own > 0
             else "<b>✗ Target contributes LESS earnings than ownership received</b> — acquiror is paying above the target's current earnings weight. Synergies must close the gap."}
            Gap: {ni_over_own:+.1f}pp.
            </div>
            """, unsafe_allow_html=True)

    # ── Tab 5: Sensitivity ────────────────────────────────────────────
    with tabs[5]:
        with st.spinner("Building sensitivity grid…"):
            df_sens = sensitivity_grid(p)
        render_sensitivity(df_sens, p)

    # ── Tab 6: Case Summary ───────────────────────────────────────────
    with tabs[6]:
        render_case_summary(r, p, deal_name)


# ═══════════════════════════════════════════════════════════════════════════
# ── CUSTOM DEAL BUILDER ───────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def custom_deal():
    st.markdown("## 🔧 Custom Deal Builder")
    st.markdown("""
    <div class="explain-box">
    Enter NSE tickers to auto-fetch financials from Yahoo Finance, or fill in manually.
    All monetary values in <b>₹ Crores</b>. For non-listed targets (e.g. private companies,
    IBC acquisitions), leave the ticker blank and enter financials manually.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Step 1 — Acquiror")
    c1, c2 = st.columns(2)
    acq_tick = c1.text_input("Acquiror ticker", placeholder="HDFCBANK.NS", key="cust_acq_t")
    acq_name = c2.text_input("Acquiror name", value="Acquiror Co.", key="cust_acq_n")

    acq_data = {}
    if acq_tick:
        with st.spinner(f"Fetching {acq_tick}…"):
            acq_data = fetch_stock_data(acq_tick)
        if acq_data.get("price"):
            st.success(f"✓ {acq_tick}: Price ₹{acq_data['price']} · "
                       f"Shares {acq_data['shares']} Cr · EPS ₹{acq_data['eps']}")

    ca1, ca2, ca3, ca4 = st.columns(4)
    acq_rev     = ca1.number_input("Acquiror Revenue (₹ Cr)",  value=float(acq_data.get("revenue", 10000) or 10000),  min_value=1.0, key="cust_ar")
    acq_ni      = ca2.number_input("Acquiror Net Income (₹ Cr)",value=float(acq_data.get("net_income", 1000) or 1000), key="cust_ani")
    acq_shares  = ca3.number_input("Acquiror Shares (Cr)",      value=float(acq_data.get("shares", 100) or 100),        min_value=0.1, key="cust_ash")
    acq_price   = ca4.number_input("Acquiror Share Price (₹)",  value=float(acq_data.get("price", 500) or 500),          min_value=0.1, key="cust_ap")
    acq_eps_auto = acq_ni / acq_shares if acq_shares > 0 else 0
    acq_ebitda_m = ca1.number_input("Acquiror EBITDA margin (%)", value=20.0, min_value=0.0, max_value=80.0, key="cust_aebitda")

    st.markdown("### Step 2 — Target")
    cb1, cb2 = st.columns(2)
    tgt_tick = cb1.text_input("Target ticker (optional)", placeholder="MINDTREE.NS", key="cust_tgt_t")
    tgt_name = cb2.text_input("Target name", value="Target Co.", key="cust_tgt_n")

    tgt_data = {}
    if tgt_tick:
        with st.spinner(f"Fetching {tgt_tick}…"):
            tgt_data = fetch_stock_data(tgt_tick)
        if tgt_data.get("price"):
            st.success(f"✓ {tgt_tick}: Price ₹{tgt_data['price']} · "
                       f"Shares {tgt_data['shares']} Cr · EPS ₹{tgt_data['eps']}")

    ct1, ct2, ct3, ct4 = st.columns(4)
    tgt_rev      = ct1.number_input("Target Revenue (₹ Cr)",   value=float(tgt_data.get("revenue", 2000) or 2000),    min_value=0.1, key="cust_tr")
    tgt_ni       = ct2.number_input("Target Net Income (₹ Cr)", value=float(tgt_data.get("net_income", 200) or 200),   key="cust_tni")
    tgt_shares   = ct3.number_input("Target Shares (Cr)",        value=float(tgt_data.get("shares", 20) or 20),          min_value=0.0, key="cust_tsh")
    tgt_price    = ct4.number_input("Target Share Price (₹)",    value=float(tgt_data.get("price", 800) or 800),          min_value=0.0, key="cust_tp")
    tgt_eps_auto = tgt_ni / tgt_shares if tgt_shares > 0 else 0
    tgt_ebitda_m = ct1.number_input("Target EBITDA margin (%)", value=15.0, min_value=0.0, max_value=80.0, key="cust_tebitda")
    tgt_net_assets_def = ct2.number_input("Target net assets (₹ Cr)", value=float(tgt_rev * 0.4), key="cust_tna")

    st.markdown("### Step 3 — Deal structure")
    d_custom = dict(
        acq_name=acq_name, acq_ticker=acq_tick,
        acq_revenue=acq_rev, acq_ebitda_margin=acq_ebitda_m,
        acq_ni=acq_ni, acq_shares=acq_shares,
        acq_share_price=acq_price, acq_eps=acq_eps_auto, acq_tax_rate=25.17,
        tgt_name=tgt_name, tgt_ticker=tgt_tick,
        tgt_revenue=tgt_rev, tgt_ebitda_margin=tgt_ebitda_m,
        tgt_ni=tgt_ni, tgt_shares=tgt_shares,
        tgt_share_price=tgt_price, tgt_eps=tgt_eps_auto,
        tgt_net_assets=tgt_net_assets_def,
        premium_pct=15.0, cash_pct=50.0, stock_pct=50.0,
        debt_raised=tgt_price*tgt_shares*0.5*1.15,
        debt_rate=9.0, cash_from_balance_sheet=0.0,
        revenue_synergies=tgt_rev*0.02, cost_synergies=tgt_rev*0.03,
        integration_costs=tgt_rev*0.05, intangible_da=tgt_rev*0.04,
    )
    ov = assumptions_panel(d_custom, kp="cust")

    full_p = {**d_custom, **ov,
              "acq_name": acq_name, "tgt_name": tgt_name,
              "acq_revenue": acq_rev, "acq_ni": acq_ni,
              "acq_shares": acq_shares, "acq_share_price": acq_price,
              "acq_eps": acq_eps_auto, "acq_ebitda_margin": acq_ebitda_m,
              "tgt_revenue": tgt_rev, "tgt_ni": tgt_ni,
              "tgt_shares": tgt_shares, "tgt_share_price": tgt_price,
              "tgt_eps": tgt_eps_auto, "tgt_ebitda_margin": tgt_ebitda_m}

    if st.button("🤝 Run M&A Model", type="primary",
                 use_container_width=True, key="run_cust"):
        with st.spinner("Computing…"):
            res = run_ma_model(full_p)
        st.session_state["cust_res_ma"] = res
        st.session_state["cust_par_ma"] = full_p

    if "cust_res_ma" in st.session_state:
        render_results(st.session_state["cust_res_ma"],
                       st.session_state["cust_par_ma"],
                       f"{acq_name} + {tgt_name}")


# ═══════════════════════════════════════════════════════════════════════════
# ── MAIN ─────────────────────────────────────────────────────────────────
# ═══════════════════════════════════════════════════════════════════════════

def main():
    st.markdown("""
    <div style="background:#0c0c0c;border:1px solid #1a1a1a;border-radius:10px;
                padding:18px 22px;margin-bottom:18px">
      <div style="font-size:10px;color:#475569;letter-spacing:.1em;text-transform:uppercase">
        Portfolio Project · Samaksh Sha · Finance & Economics, FLAME University
      </div>
      <div style="font-size:24px;font-weight:700;color:#f1f5f9;margin-top:3px">
        🤝 M&A Merger Model — Accretion / Dilution Engine
      </div>
      <div style="font-size:12px;color:#64748b;margin-top:3px">
        5 pre-fitted Indian deals · custom deal builder with live yfinance data ·
        Full explanations on every input and output
      </div>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Select deal")
        options = list(DEALS.keys()) + ["──────────────", "🔧 Custom Deal"]
        choice  = st.radio("", options,
                           format_func=lambda x: f"{DEALS[x]['flag']}  {x}"
                                                  if x in DEALS else x,
                           label_visibility="collapsed", key="deal_sel")

    if choice in ("──────────────", ""):
        st.info("Select a deal from the sidebar to begin.")
        return

    if choice == "🔧 Custom Deal":
        custom_deal()
        return

    deal = DEALS[choice]

    st.markdown(f"## {deal['flag']}  {choice}  <span style='font-size:13px;color:#64748b'>({deal['year']})</span>",
                unsafe_allow_html=True)

    col_desc, col_live = st.columns([3, 1])

    with col_desc:
        tags_html = "".join(
            f'<span class="tag" style="background:#1e3a5f;color:#93c5fd">{t}</span>'
            for t in deal["tags"]
        )
        st.markdown(
            f'<div style="background:#0f0f0f;border:1px solid #1e1e1e;border-radius:8px;padding:12px 15px">'
            f'<div style="font-size:10px;color:#64748b;text-transform:uppercase;letter-spacing:.07em;margin-bottom:4px">{deal["type"]}</div>'
            f'<div style="font-size:13px;color:#e2e8f0">{deal["desc"]}</div>'
            f'<div class="thesis"><b style="color:#93c5fd;font-size:10px">Investment thesis:</b><br>{deal["thesis"]}</div>'
            f'{tags_html}</div>', unsafe_allow_html=True)

    with col_live:
        acq_live = fetch_stock_data(deal["acq_ticker"]) if deal.get("acq_ticker") else {}
        tgt_live = fetch_stock_data(deal["tgt_ticker"]) if deal.get("tgt_ticker") else {}
        st.markdown(
            f'<div style="background:#0f0f0f;border:1px solid #1e1e1e;border-radius:8px;padding:12px 15px">'
            f'<div style="font-size:10px;color:#64748b;margin-bottom:6px">Live prices</div>'
            f'<div style="font-size:11px;color:#94a3b8">'
            f'<b>{deal["acq_name"]}:</b> ₹{acq_live.get("price","—")}<br>'
            f'<b>{deal["tgt_name"]}:</b> ₹{tgt_live.get("price","—")}<br><br>'
            f'<span style="font-size:10px;color:#475569">Model uses approximate FY23/24 financials for deal-era accuracy</span>'
            f'</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    ov = assumptions_panel(deal, kp=choice.replace(" ","_").replace("+",""))
    full_p = {**deal, **ov}

    key_res = f"res_ma_{choice}"; key_par = f"par_ma_{choice}"

    if st.button(f"🤝  Run M&A Model — {choice}", type="primary",
                 use_container_width=True, key=f"run_{choice.replace(' ','_')}"):
        with st.spinner("Computing M&A model…"):
            res = run_ma_model(full_p)
        st.session_state[key_res] = res
        st.session_state[key_par] = full_p

    if key_res in st.session_state:
        render_results(st.session_state[key_res], st.session_state[key_par], choice)


if __name__ == "__main__":
    main()