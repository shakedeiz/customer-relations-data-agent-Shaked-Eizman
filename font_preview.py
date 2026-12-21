import streamlit as st

st.set_page_config(page_title="Font Preview", layout="wide")

SAMPLE_QUESTION = "Show me 5 examples of refund complaints"
SAMPLE_ANSWER = (
    "Here are 5 refund complaint samples from the REFUND category. "
    "Customers most commonly cite delayed processing and missing confirmation emails "
    "as their primary frustrations."
)
SAMPLE_CODE = "get_samples(category='REFUND', intent='track_refund', n=5)"

OPTIONS = [
    {
        "label": "A — Minimal / Swiss",
        "import": "https://fonts.googleapis.com/css2?family=Geist:wght@400;600;700&family=Geist+Mono&display=swap",
        "body": "Geist, sans-serif",
        "mono": "'Geist Mono', monospace",
    },
    {
        "label": "B — Corporate / Enterprise",
        "import": "https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono&display=swap",
        "body": "Inter, sans-serif",
        "mono": "'JetBrains Mono', monospace",
    },
    {
        "label": "C — Editorial / Data",
        "import": "https://fonts.googleapis.com/css2?family=Sora:wght@600;700&family=Source+Sans+3:wght@400;600&family=Source+Code+Pro&display=swap",
        "body": "'Source Sans 3', sans-serif",
        "mono": "'Source Code Pro', monospace",
        "heading": "Sora, sans-serif",
    },
    {
        "label": "D — Humanist / Warm",
        "import": "https://fonts.googleapis.com/css2?family=Nunito+Sans:wght@400;600;700&family=Fira+Code&display=swap",
        "body": "'Nunito Sans', sans-serif",
        "mono": "'Fira Code', monospace",
    },
    {
        "label": "E — Technical / Monochrome",
        "import": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Space+Mono&display=swap",
        "body": "'Space Grotesk', sans-serif",
        "mono": "'Space Mono', monospace",
    },
]

st.markdown("## Font Preview — pick one for the main app")
st.caption("Each card below shows the same UI elements rendered in a different font.")
st.divider()

for opt in OPTIONS:
    heading_font = opt.get("heading", opt["body"])
    uid = opt["label"][0].lower()  # a, b, c, d, e

    st.markdown(f"""
<link href="{opt['import']}" rel="stylesheet">
<div style="
    font-family: {opt['body']};
    background: #FFFFFF;
    border-radius: 8px;
    border-left: 5px solid #0694A2;
    padding: 20px 26px;
    margin-bottom: 32px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.08);
">
    <div style="font-size:10px; font-weight:700; color:#0694A2; letter-spacing:0.12em;
                text-transform:uppercase; margin-bottom:6px;">
        Option {opt['label']}
    </div>
    <div style="font-family:{heading_font}; font-size:18px; font-weight:700;
                color:#1E3A5F; margin-bottom:12px;">
        Q: {SAMPLE_QUESTION}
    </div>
    <hr style="border:none; border-top:1px solid #E2EAF0; margin:10px 0;">
    <div style="background:#F7FAFC; border-left:3px solid #CBD5E0; padding:6px 10px;
                font-family:{opt['mono']}; font-size:12px; color:#6B7280;
                border-radius:0 4px 4px 0; margin-bottom:12px;">
        Router → structured &nbsp;|&nbsp; Tool call: {SAMPLE_CODE}
    </div>
    <div style="font-size:10px; font-weight:700; color:#0694A2; letter-spacing:0.12em;
                text-transform:uppercase; margin-bottom:6px;">Answer</div>
    <div style="font-size:15px; color:#1A1A2E; line-height:1.7;">{SAMPLE_ANSWER}</div>
</div>
""", unsafe_allow_html=True)
