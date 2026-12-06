"""Reusable Streamlit UI components inspired by the original vnindex-main design."""
from __future__ import annotations

from html import escape
import unicodedata
import streamlit as st



APP_CSS = r"""
<style>
:root {
  --vr-bg: #F3F2EE;
  --vr-surface: #FBFAF7;
  --vr-surface-2: #EEECE6;
  --vr-border: #E2DFD7;
  --vr-border-strong: #CFCBC1;
  --vr-ink: #1D1C1A;
  --vr-text-2: #5F5C56;
  --vr-text-3: #918D84;
  --vr-green: #3F7D58;
  --vr-green-bg: #E5EFE7;
  --vr-red: #B23A2E;
  --vr-red-bg: #F6E4E0;
  --vr-blue: #3D5A80;
  --vr-orange: #C0662B;
  --vr-radius: 9px;
}

html, body, [class*="css"] {
  font-family: Inter, "Segoe UI", Arial, sans-serif;
  color: var(--vr-ink);
  font-feature-settings: "cv11", "ss01";
}

[data-testid="stAppViewContainer"] {
  background: var(--vr-bg);
}

[data-testid="stHeader"] {
  background: rgba(243,242,238,.94);
}

[data-testid="stMainBlockContainer"] {
  max-width: 1380px;
  padding: 1.55rem 2.1rem 3.1rem;
}

/* =====================================================
   SIDEBAR
   ===================================================== */

/* Sidebar background and base typography. */
section[data-testid="stSidebar"] {
  background: var(--vr-ink);
  border-right: 1px solid #34322E;
}

section[data-testid="stSidebar"] > div {
  background: var(--vr-ink);
}

section[data-testid="stSidebar"] * {
  color: #D9D6CE;
}

section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
  color: #BDB9B0;
}

section[data-testid="stSidebar"] hr {
  border-color: rgba(243,242,238,.12);
}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  color: #8A867E;
}

/* Sidebar buttons. */
section[data-testid="stSidebar"] [data-testid="stButton"] button {
  background: #F3F2EE;
  border: 1px solid #F3F2EE;
  color: #1D1C1A;
  border-radius: 6px;
  min-height: 2.45rem;
  font-weight: 650;
}

section[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
  background: #E5E2DA;
  border-color: #E5E2DA;
  color: #1D1C1A;
}

/* Custom page links created by st.sidebar.page_link(). */
section[data-testid="stSidebar"] a {
  display: flex;
  align-items: center;
  border-radius: 6px;
  margin: 3px 5px;
  padding: .55rem .65rem;
  color: #C9C5BC !important;
  font-size: .91rem !important;
  font-weight: 700 !important;
  text-decoration: none !important;
  transition: background .15s ease, color .15s ease;
}

/* Make module names bold. */
section[data-testid="stSidebar"] a p {
  color: inherit !important;
  font-weight: 700 !important;
}

/* Hover state. */
section[data-testid="stSidebar"] a:hover {
  background: rgba(243,242,238,.08);
  color: #F3F2EE !important;
}

/* Currently selected page, if Streamlit exposes aria-current. */
section[data-testid="stSidebar"] a[aria-current="page"] {
  background: #F3F2EE;
  color: #1D1C1A !important;
  font-weight: 750 !important;
}

/* =====================================================
   PAGE HEADINGS
   ===================================================== */

.vr-page-head {
  display: flex;
  align-items: flex-end;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
  margin: .05rem 0 1.35rem;
}

.vr-page-copy {
  min-width: 0;
}

.vr-kicker {
  font-size: .67rem;
  text-transform: uppercase;
  letter-spacing: .12em;
  color: var(--vr-text-3);
  font-weight: 700;
  margin: 0 0 .38rem;
}

.vr-page-head h1 {
  font-family: "Segoe UI", Inter, Arial, sans-serif !important;
  color: var(--vr-ink) !important;
  font-size: clamp(1.8rem, 2.7vw, 2.35rem) !important;
  font-weight: 600 !important;
  letter-spacing: normal;
  word-spacing: normal;
  font-kerning: normal;
  font-feature-settings: normal;
  line-height: 1.16 !important;
  margin: 0 !important;
  padding: 0 !important;
}

.vr-page-head p {
  color: var(--vr-text-2) !important;
  font-size: .9rem;
  line-height: 1.55;
  margin: .42rem 0 0 !important;
  max-width: 820px;
}

.vr-header-meta {
  display: inline-flex;
  align-items: center;
  border: 1px solid var(--vr-border);
  background: var(--vr-surface);
  color: var(--vr-text-2);
  border-radius: 999px;
  padding: .38rem .72rem;
  font-size: .73rem;
  font-weight: 600;
  white-space: normal;
}

/* =====================================================
   OVERVIEW INTRO
   ===================================================== */

.vr-overview-intro {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 1.5rem;
  flex-wrap: wrap;
  background: var(--vr-surface);
  border: 1px solid var(--vr-border);
  border-radius: var(--vr-radius);
  padding: 1.55rem 1.7rem;
  margin: .05rem 0 1.15rem;
}

.vr-overview-intro h1 {
  font-family: Georgia, "Times New Roman", serif !important;
  color: var(--vr-ink) !important;
  font-size: clamp(2rem, 3vw, 2.5rem) !important;
  font-weight: 600 !important;
  line-height: 1.12 !important;
  margin: 0 !important;
  padding: 0 !important;
}

.vr-overview-intro p {
  color: var(--vr-text-2) !important;
  max-width: 720px;
  margin: .45rem 0 0 !important;
  font-size: .9rem;
}

.vr-intro-chips {
  display: flex;
  flex-wrap: wrap;
  gap: .45rem;
}

.vr-intro-chip {
  border: 1px solid var(--vr-border);
  background: var(--vr-bg);
  border-radius: 999px;
  padding: .38rem .68rem;
  color: var(--vr-text-2);
  font-size: .72rem;
  white-space: nowrap;
}

/* =====================================================
   KPI CARDS
   ===================================================== */

/* KPI cards deliberately use wrapping values (no Streamlit metric ellipsis). */

/* =====================================================
   KPI CARDS - UNIFORM SIZE AND ALIGNMENT
   ===================================================== */

.vr-kpi {
  box-sizing: border-box;
  width: 100%;
  height: 150px;
  min-height: 150px;
  padding: .9rem 1.05rem;
  display: flex;
  flex-direction: column;
  background: var(--vr-surface);
  border: 1px solid var(--vr-border);
  border-radius: var(--vr-radius);
  min-width: 0;
}

.vr-kpi-label {
  color: var(--vr-text-3);
  font-size: .71rem;
  letter-spacing: .055em;
  text-transform: uppercase;
  font-weight: 650;
  margin-bottom: .55rem;
  min-height: 1rem;
}

.vr-kpi-value {
  color: var(--vr-ink);
  font-family: "Segoe UI", Inter, Arial, sans-serif;
  font-size: clamp(1.35rem, 1.65vw, 1.65rem);
  line-height: 1.2;
  font-weight: 750;
  font-variant-numeric: lining-nums tabular-nums;
  font-feature-settings: "tnum" 1, "lnum" 1;
  letter-spacing: normal;
  white-space: nowrap;
}

.vr-kpi-sub {
  color: var(--vr-text-2);
  font-size: .73rem;
  line-height: 1.35;
  margin-top: auto;
  padding-top: .4rem;
}

.vr-kpi-range {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 18px minmax(0, 1fr);
  gap: .25rem;
  align-items: center;
  flex: 1;
  min-width: 0;
}

.vr-kpi-range > div {
  min-width: 0;
}

.vr-kpi-range .range-number {
  color: var(--vr-ink);
  font-family: "Segoe UI", Inter, Arial, sans-serif;
  font-size: clamp(1.15rem, 1.5vw, 1.5rem);
  line-height: 1.2;
  font-weight: 750;
  font-variant-numeric: lining-nums tabular-nums;
  font-feature-settings: "tnum" 1, "lnum" 1;
  letter-spacing: -.035em;
  white-space: nowrap;
  text-align: center;
}

.vr-kpi-range .range-caption {
  font-size: .65rem;
  color: var(--vr-text-3);
  text-transform: uppercase;
  letter-spacing: .05em;
  margin-top: .3rem;
  text-align: center;
}

.vr-kpi-delta {
  display: inline-flex;
  align-self: flex-start;
  margin-top: .38rem;
  padding: .12rem .38rem;
  border-radius: 999px;
  font-size: .72rem;
  font-weight: 600;
}

.vr-kpi-delta.up {
  color: var(--vr-green);
  background: var(--vr-green-bg);
}

.vr-kpi-delta.down {
  color: var(--vr-red);
  background: var(--vr-red-bg);
}


/* =====================================================
   CONTENT CARDS AND SECTIONS
   ===================================================== */

.vr-section {
  margin: 1.2rem 0 .65rem;
}

.vr-section h3 {
  color: var(--vr-ink);
  font-family: Inter, "Segoe UI", sans-serif;
  font-size: 1.02rem;
  font-weight: 700;
  letter-spacing: -.015em;
  margin: 0;
}

.vr-section p {
  color: var(--vr-text-2);
  font-size: .79rem;
  margin: .2rem 0 0;
}

.vr-panel {
  background: var(--vr-surface);
  border: 1px solid var(--vr-border);
  border-radius: var(--vr-radius);
  padding: 1rem 1.1rem;
  min-width: 0;
}

.vr-panel-title {
  color: var(--vr-ink);
  font-weight: 700;
  font-size: .9rem;
  margin-bottom: .3rem;
}

.vr-muted {
  color: var(--vr-text-2);
  font-size: .77rem;
  line-height: 1.5;
}

.vr-pill {
  display: inline-flex;
  border: 1px solid var(--vr-border);
  border-radius: 99px;
  padding: .25rem .58rem;
  color: var(--vr-text-2);
  background: var(--vr-surface-2);
  font-size: .7rem;
  font-weight: 650;
}

.vr-model-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0,1fr));
  gap: .55rem;
}

.vr-model-chip {
  background: var(--vr-surface);
  border: 1px solid var(--vr-border);
  border-radius: 7px;
  padding: .62rem .72rem;
  color: #3A3834;
  font-size: .78rem;
  font-weight: 650;
}

.vr-model-chip span {
  color: var(--vr-green);
  margin-right: .38rem;
}

.vr-result-list {
  list-style: none;
  margin: 0;
  padding: 0;
}

.vr-result-list li {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: .85rem;
  padding: .72rem 0;
  border-bottom: 1px solid var(--vr-border);
  font-size: .81rem;
}

.vr-result-list li:last-child {
  border-bottom: 0;
}

.vr-result-label {
  color: var(--vr-text-2);
  min-width: 0;
}

.vr-result-value {
  color: var(--vr-ink);
  font-weight: 700;
  text-align: right;
  white-space: nowrap;
}

.vr-result-sub {
  display: block;
  color: var(--vr-text-3);
  font-weight: 450;
  font-size: .7rem;
  margin-top: .15rem;
}

.vr-footer {
  color: var(--vr-text-3);
  font-size: .71rem;
  text-align: center;
  border-top: 1px solid var(--vr-border);
  margin-top: 2rem;
  padding-top: .9rem;
}

/* =====================================================
   STREAMLIT CONTROLS, TABLES AND ALERTS
   ===================================================== */

.stButton > button,
.stDownloadButton > button {
  border-radius: 6px;
  min-height: 2.35rem;
  font-weight: 650;
}

.stButton > button[kind="primary"] {
  background: var(--vr-ink);
  border-color: var(--vr-ink);
  color: #F3F2EE;
  box-shadow: none;
}

.stButton > button[kind="primary"]:hover {
  background: #383631;
  border-color: #383631;
  color: #fff;
}

[data-testid="stSelectbox"] div[data-baseweb="select"],
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
  border-radius: 6px;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
  border: 1px solid var(--vr-border);
  border-radius: 7px;
  overflow: hidden;
}

[data-testid="stTabs"] [data-baseweb="tab-list"] {
  gap: .25rem;
  border-bottom: 1px solid var(--vr-border);
}

[data-testid="stTabs"] button[role="tab"] {
  border-radius: 5px 5px 0 0;
  font-weight: 600;
}

[data-testid="stExpander"] {
  border: 1px solid var(--vr-border);
  border-radius: 7px;
  background: var(--vr-surface);
}

[data-testid="stAlert"] {
  border-radius: 7px;
}

[data-testid="stRadio"] [role="radiogroup"] {
  gap: .22rem;
}

[data-testid="stRadio"] label {
  font-size: .81rem;
}

[data-testid="stSegmentedControl"] [role="radiogroup"] {
  background: var(--vr-surface-2);
  border: 1px solid var(--vr-border);
  border-radius: 7px;
  padding: 3px;
  gap: 3px;
}

[data-testid="stSegmentedControl"] button {
  color: var(--vr-text-2) !important;
  border-radius: 5px !important;
  font-weight: 600 !important;
}

[data-testid="stSegmentedControl"] button[aria-checked="true"] {
  background: var(--vr-ink) !important;
  color: var(--vr-surface) !important;
}

hr {
  border-color: var(--vr-border) !important;
}

/* =====================================================
   LAYOUT
   ===================================================== */

/* Keep page columns and embedded chart components within the content width. */
[data-testid="stHorizontalBlock"] {
  gap: 1rem;
}

[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--vr-surface);
  border-color: var(--vr-border);
  border-radius: 8px;
}

[data-testid="stMainBlockContainer"] > div {
  min-width: 0;
}

/* =====================================================
   RESPONSIVE
   ===================================================== */

@media (max-width: 1100px) {
  [data-testid="stMainBlockContainer"] {
    padding: 1.15rem 1.2rem 2.2rem;
  }

.vr-kpi {
  height: 140px;
  min-height: 140px;
  padding: .8rem .85rem;
}

.vr-kpi-value {
  font-size: 1.35rem;
}

.vr-kpi-range .range-number {
  font-size: 1.15rem;
}

  .vr-model-grid {
    grid-template-columns: repeat(2, minmax(0,1fr));
  }
}

@media (max-width: 700px) {
  [data-testid="stMainBlockContainer"] {
    padding: .95rem .75rem 2rem;
  }

  .vr-overview-intro {
    padding: 1.1rem;
  }

  .vr-page-head h1 {
    font-size: 1.75rem !important;
  }

  .vr-kpi-range .range-number {
    font-size: 1rem;
  }
}

/* =====================================================
   KPI CARDS - CENTER ALL CONTENT
   ===================================================== */

.vr-kpi {
  align-items: center;
  justify-content: flex-start;
  text-align: center;
}

/* Tiêu đề */
.vr-kpi-label {
  width: 100%;
  text-align: center;
}

/* Các giá trị chính */
.vr-kpi-value {
  width: 100%;
  text-align: center;
  font-size: clamp(1.2rem, 1.55vw, 1.55rem);
}

/* Phần tăng/giảm */
.vr-kpi-delta {
  align-self: center;
}

/* Chú thích */
.vr-kpi-sub {
  width: 100%;
  text-align: center;
}

/* Riêng ô Biên độ phiên */
.vr-kpi-range {
  width: 100%;
  flex: none;
  margin-top: .1rem;
  grid-template-columns: minmax(0, 1fr) 18px minmax(0, 1fr);
  align-items: center;
}

.vr-kpi-range .range-number {
  font-size: clamp(1.2rem, 1.45vw, 1.45rem);
  text-align: center;
}

.vr-kpi-range .range-caption {
  text-align: center;
}


/* =====================================================
   KPI ALIGNMENT - FINAL ADJUSTMENT
   ===================================================== */

/* Center all KPI values horizontally */
.vr-kpi-value {
    width: 100%;
    text-align: center !important;
}

/* Remove LOW / HIGH captions in range card */
.vr-kpi-range .range-caption {
    display: none !important;
}

/* Center the two range values as one group */
.vr-kpi-range {
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    gap: 16px !important;
    width: 100%;
    margin: auto 0 !important;
    flex: 1;
}

.vr-kpi-range > div {
    flex: 0 0 auto !important;
    min-width: 0;
    text-align: center !important;
}

.vr-kpi-range .range-number {
    text-align: center !important;
    font-size: 1.4rem;
}

/* Center the main values vertically in the available space */
.vr-kpi > .vr-kpi-value {
    margin-top: auto;
    margin-bottom: auto;
}

</style>
"""



def inject_app_style() -> None:
    st.markdown(APP_CSS, unsafe_allow_html=True)


def _display_text(value: object) -> str:
    """Normalize Unicode so Vietnamese accents use precomposed code points."""
    return unicodedata.normalize("NFC", str(value))


def page_header(kicker: str, title: str, subtitle: str, meta: str | None = None) -> None:
    kicker = _display_text(kicker)
    title = _display_text(title)
    subtitle = _display_text(subtitle)
    meta = _display_text(meta) if meta else None
    meta_html = f'<div class="vr-header-meta">{escape(str(meta))}</div>' if meta else ""
    st.markdown(
        f'''<header class="vr-page-head">
          <div class="vr-page-copy">
            <div class="vr-kicker">{escape(str(kicker))}</div>
            <h1>{escape(str(title))}</h1>
            <p>{escape(str(subtitle))}</p>
          </div>
          {meta_html}
        </header>''',
        unsafe_allow_html=True,
    )


def overview_intro(title: str, subtitle: str, chips: list[str] | None = None) -> None:
    title = _display_text(title)
    subtitle = _display_text(subtitle)
    chip_html = "".join(f'<span class="vr-intro-chip">{escape(_display_text(x))}</span>' for x in (chips or []))
    st.markdown(
        f'''<section class="vr-overview-intro">
          <div><div class="vr-kicker">ĐỒ ÁN TỐT NGHIỆP FINTECH</div>
          <h1>{escape(str(title))}</h1><p>{escape(str(subtitle))}</p></div>
          <div class="vr-intro-chips">{chip_html}</div>
        </section>''',
        unsafe_allow_html=True,
    )


def format_vi_number(value: float, decimals: int = 2) -> str:
    """Format a number with Vietnamese separators (1.234,56)."""
    text = f"{float(value):,.{int(decimals)}f}"
    return text.replace(",", "\x00").replace(".", ",").replace("\x00", ".")


def metric_card(label: str, value: str, sub: str | None = None, delta: str | None = None, delta_positive: bool | None = None) -> None:
    sub_html = f'<div class="vr-kpi-sub">{escape(str(sub))}</div>' if sub else ""
    if delta is not None:
        tone = "up" if delta_positive else "down" if delta_positive is False else ""
        delta_html = f'<div class="vr-kpi-delta {tone}">{escape(str(delta))}</div>'
    else:
        delta_html = ""
    st.markdown(
        f'<div class="vr-kpi"><div class="vr-kpi-label">{escape(str(label))}</div>'
        f'<div class="vr-kpi-value">{escape(str(value))}</div>{delta_html}{sub_html}</div>',
        unsafe_allow_html=True,
    )


def range_metric_card(label: str, low: float, high: float, sub: str | None = None) -> None:
    sub_html = f'<div class="vr-kpi-sub">{escape(str(sub))}</div>' if sub else ""
    st.markdown(
        f'''<div class="vr-kpi">
          <div class="vr-kpi-label">{escape(str(label))}</div>
          <div class="vr-kpi-range">
            <div><div class="range-number">{format_vi_number(low, 2)}</div><div class="range-caption">Thấp</div></div>
            <div style="color:var(--vr-text-3);text-align:center">–</div>
            <div><div class="range-number">{format_vi_number(high, 2)}</div><div class="range-caption">Cao</div></div>
          </div>{sub_html}
        </div>''',
        unsafe_allow_html=True,
    )


def section_header(title: str, caption: str | None = None) -> None:
    caption_html = f"<p>{escape(str(caption))}</p>" if caption else ""
    st.markdown(f'<div class="vr-section"><h3>{escape(str(title))}</h3>{caption_html}</div>', unsafe_allow_html=True)


def panel_title(title: str, caption: str | None = None) -> None:
    caption_html = f'<div class="vr-muted">{escape(str(caption))}</div>' if caption else ""
    st.markdown(f'<div class="vr-panel-title">{escape(str(title))}</div>{caption_html}', unsafe_allow_html=True)


def model_grid(names: list[str]) -> None:
    items = "".join(f'<div class="vr-model-chip"><span>●</span>{escape(str(name))}</div>' for name in names)
    st.markdown(f'<div class="vr-model-grid">{items}</div>', unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(
        '<div class="vr-footer">VN-Risk AI · Volatility Forecasting &amp; Risk Analysis · '
        'Kết quả phục vụ nghiên cứu, không phải khuyến nghị đầu tư.</div>',
        unsafe_allow_html=True,
    )


