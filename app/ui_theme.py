"""Shared presentation layer; analysis controls and chart data stay on each page."""

HUB_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Source+Sans+3:wght@400;500;600;700&display=swap');
:root {
  --hub-ink: #142d41; --hub-muted: #5e7382; --hub-accent: #0f6c8d;
  --hub-action: #ff4b4b; --hub-navy: #0b2f57;
  --hub-border: #dce5e9; --hub-panel: #ffffff; --hub-soft: #edf4f5;
}
.stApp {
  background: radial-gradient(ellipse at 90% 0%, #e1f1ef 0%, transparent 40%), #f3f8ff;
  color: var(--hub-ink);
}
html, body, [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"],
[data-testid="stWidgetLabel"], input, select, textarea {
  font-family: "Source Sans 3", sans-serif;
}
h1, h2, h3, .main-header, .sub-header {
  font-family: "Space Grotesk", sans-serif !important;
  color: var(--hub-ink); letter-spacing: -.035em;
}
h2 { font-size: 1.55rem !important; }
h3 { font-size: 1.15rem !important; }
p.main-header { font-size: clamp(1.8rem, 3vw, 2.55rem) !important; font-weight: 600; line-height: 1.15; margin: 0 0 .6rem; }
.sub-header { font-size: 1.25rem; margin-top: 1.25rem; }
[data-testid="stMainBlockContainer"], .main .block-container {
  width: 100%; max-width: none; box-sizing: border-box;
  padding: 6rem clamp(1.5rem, 3vw, 3rem) 3rem;
}
[data-testid="stHeader"] { background: var(--hub-navy); border-bottom: 3px solid #1a577c; height: 72px; }
[data-testid="stHeader"]::before, [data-testid="stHeader"]::after {
  position: absolute; left: 3.5rem; right: 10rem; pointer-events: none;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
[data-testid="stHeader"]::before {
  content: "Branch Intelligence Hub"; top: .55rem;
  font: 700 1.25rem "Space Grotesk", sans-serif; color: #fff;
}
[data-testid="stHeader"]::after {
  content: "Market intelligence. Network strategy. Confident decisions."; top: 2.45rem;
  font: 600 .8rem "Source Sans 3", sans-serif; color: #d5e7ff;
}
[data-testid="stHeader"] button { color: #f0f6ff; }
[data-testid="stHeader"] button [data-testid="stIconMaterial"] { color: inherit; }
[data-testid="stHeader"] button:hover { background: #ffffff1a; color: #fff; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #f4f8ff, #edf6ff); border-right: 1px solid var(--hub-border); }
[data-testid="stSidebarNav"] a { border-radius: 7px; font-size: .94rem; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background: #e0edf8; box-shadow: inset 3px 0 var(--hub-action); font-weight: 700; }
.sidebar-brand { margin: .5rem 0 1.6rem; padding-bottom: 1.1rem; border-bottom: 1px solid #cfdde3; }
.sidebar-brand strong { display: block; font: 600 1.2rem "Space Grotesk", sans-serif; letter-spacing: -.04em; }
.sidebar-brand span, .eyebrow { font-size: .72rem; font-weight: 700; letter-spacing: .15em; text-transform: uppercase; color: var(--hub-accent); }
[data-testid="stMetric"] { background: var(--hub-panel); border: 1px solid var(--hub-border); border-top: 3px solid #9cbcc7; border-radius: 9px; padding: 1rem 1.1rem; height: 100%; }
[data-testid="stMetricLabel"] { color: var(--hub-muted); }
[data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] > div { white-space: normal; overflow: visible; }
[data-testid="stMetricValue"] { font-family: "Space Grotesk", sans-serif; font-size: clamp(1.55rem, 2.5vw, 2.3rem); font-variant-numeric: tabular-nums; letter-spacing: -.04em; }
[data-testid="stExpander"] { background: #ffffff8c; border-radius: 8px; }
[data-testid="stExpander"] details { border: 1px solid var(--hub-border); border-radius: 8px; }
[data-testid="stExpander"] summary { font-size: .9rem; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"] { border: 1px solid var(--hub-border); border-radius: 9px; background: #fff; }
[data-testid="stBaseButton-primary"] { border-radius: 7px; font-weight: 600; }
[data-testid="stBaseButton-secondary"], [data-testid="stDownloadButton"] button { border-radius: 7px; border-color: #c5d5dd; }
[data-baseweb="tab-list"] { gap: 1.25rem; border-bottom: 1px solid var(--hub-border); }
[data-baseweb="tab"] { padding: .65rem .2rem; font-weight: 600; }
[data-testid="stCaptionContainer"] { color: var(--hub-muted); }
.insight-box, .reload-banner { padding: .9rem 1rem; border-radius: 8px; margin: .75rem 0; }
.insight-box { background: #edf5f6; border-left: 3px solid var(--hub-accent); color: var(--hub-ink); }
.reload-banner { background: #fff5dd; border: 1px solid #e7d5a4; font-size: .9rem; }
.hub-hero { position: relative; overflow: hidden; border-radius: 12px; padding: clamp(1.5rem, 4vw, 3rem); margin: 1rem 0 1.5rem; background: linear-gradient(110deg, #142d41 0%, #163e50 65%, #245964 100%); color: #fff; }
.hub-hero::after { content: ""; position: absolute; width: 24rem; height: 24rem; border: 1px solid #ffffff1a; border-radius: 50%; right: -6rem; top: -10rem; box-shadow: 0 0 0 4rem #ffffff05, 0 0 0 8rem #ffffff04; pointer-events: none; }
.hub-hero h2 { color: #fff; font-size: clamp(1.8rem, 3vw, 2.7rem) !important; line-height: 1.15; max-width: 32rem; padding: .7rem 0; }
.hub-hero p { color: #c9dce4; max-width: 38rem; font-size: 1.08rem; }
.hub-hero .eyebrow { color: #a4d9dd; }
.hub-step { border-top: 2px solid #b7cfd8; padding: .8rem 0; margin-bottom: 1rem; }
.hub-step strong { font: 600 1rem "Space Grotesk", sans-serif; }
.hub-step p { color: var(--hub-muted); font-size: .95rem; margin: .4rem 0 0; }
hr { border-color: var(--hub-border); }
@media (max-width: 768px) {
  [data-testid="stMainBlockContainer"], .main .block-container { padding: 5.75rem 1rem 2rem; }
  [data-testid="stAppDeployButton"] { display: none; }
  [data-testid="stHeader"]::before, [data-testid="stHeader"]::after { right: 3rem; }
  [data-testid="stHeader"]::before { font-size: 1rem; top: .8rem; }
  [data-testid="stHeader"]::after { content: "Market intelligence. Network strategy."; font-size: .7rem; }
  .hub-hero { padding: 1.4rem; }
  [data-testid="stMetric"] { padding: .75rem; }
  [data-baseweb="tab-list"] { gap: .6rem; }
}
@media (prefers-reduced-motion: no-preference) {
  .hub-hero { animation: hub-reveal .4s ease-out; }
  @keyframes hub-reveal { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }
}
</style>
"""


def configure_charts():
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.templates["hub"] = go.layout.Template(layout={
        "font": {"family": "Source Sans 3, sans-serif", "color": "#142d41", "size": 13},
        "title": {"font": {"family": "Space Grotesk, sans-serif", "size": 18}, "x": .02},
        "colorway": ["#0f6c8d", "#408f82", "#ce9854", "#557c9f", "#a66063", "#7c8e63"],
        "paper_bgcolor": "#ffffff", "plot_bgcolor": "#ffffff",
        "xaxis": {"gridcolor": "#edf2f5", "automargin": True},
        "yaxis": {"gridcolor": "#edf2f5", "automargin": True},
        "hoverlabel": {"bgcolor": "#142d41", "font": {"color": "#ffffff"}},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        "margin": {"l": 55, "r": 45, "t": 65, "b": 55},
    })
    pio.templates.default = "plotly_white+hub"
