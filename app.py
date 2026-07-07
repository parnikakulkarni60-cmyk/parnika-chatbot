"""Streamlit web UI for the recruiting Q&A chatbot, backed by chat.py's answer()."""

import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from chat import SPEND_CAP, SpendCapReached, answer, load_index, load_spend

load_dotenv()

LINKEDIN_URL = "https://www.linkedin.com/in/parnikak/"

EXAMPLE_QUESTIONS = [
    "Walk me through your experience",
    "How do you use AI in your work?",
    "What are your strongest skills?",
    "What are you looking for next?",
]

st.set_page_config(page_title="Ask Parnika", page_icon="\U0001F4AC")

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,400;12..96,500;12..96,600;12..96,700&family=Hanken+Grotesk:wght@400;500;600;700&display=swap');

    header[data-testid="stHeader"] { display: none; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }

    :root {
        --ink: #2b2320;
        --muted: #7a6b60;
        --page: #fbf8f3;
        --rust: #8E443D;
        --rust-dark: #75362f;
        --hairline: rgba(43, 35, 32, .08);
    }

    *, *::before, *::after { box-sizing: border-box; }
    .stApp { background: var(--page); overflow-x: hidden; }
    html, body, [class*="css"] { font-family: 'Hanken Grotesk', system-ui, sans-serif; color: var(--ink); }
    /* iOS Safari inflates font sizes on narrow viewports ("text autosizing") independent
       of any font-size we set, which is what usually makes a correctly-responsive page
       look "zoomed in" on a phone. This disables that behavior. */
    html { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; }

    .block-container {
        max-width: 1100px;
        width: 100%;
        margin: 0 auto;
        padding: 0 !important;
        background: transparent;
        border: none;
        box-shadow: none;
        min-height: 100vh;
        min-height: 100dvh;
        display: flex;
        flex-direction: column;
    }
    [data-testid="stVerticalBlock"] { gap: 0.4rem; }

    /* the grouped hero/transcript + input area, centered in the space left under the topbar.
       Streamlit wraps st.container in a stLayoutWrapper that must itself grow first. */
    .block-container > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {
        flex: 1 1 auto; display: flex; flex-direction: column; min-height: 0;
    }
    div.st-key-main_area {
        flex: 1; display: flex; flex-direction: column; justify-content: center;
    }

    /* ---- Topbar ---- */
    .topbar {
        display: flex; align-items: center; justify-content: space-between;
        padding: 24px 34px; border-bottom: 1px solid var(--hairline); margin-bottom: 4px;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .wordmark { font: 600 17px 'Bricolage Grotesque', sans-serif; color: var(--ink); letter-spacing: -.01em; }
    .navlink, .navlink:visited {
        background: var(--rust); color: #fff !important; text-decoration: none !important;
        font: 600 14px 'Hanken Grotesk', sans-serif; padding: 10px 18px; border-radius: 10px;
        display: inline-block; transition: background .15s;
    }
    .navlink:hover, .navlink:visited:hover { background: var(--rust-dark); color: #fff !important; }

    /* Streamlit auto-adds a "link to heading" icon to every h1-h6 it renders (for
       deep-linking, meant for long documentation pages). It's hover-only on desktop,
       which is invisible without a mouse -- but on touch devices with no hover state it
       can show up permanently instead. Not useful here, so hide it outright. */
    [data-testid="stHeaderActionElements"] { display: none !important; }

    /* ---- Hero (empty state) ---- */
    .center { padding: 56px 40px 8px; text-align: center; }
    .center h1 {
        margin: 0 0 14px; font: 600 46px/1.05 'Bricolage Grotesque', sans-serif;
        color: var(--ink); letter-spacing: -.025em;
    }
    .center .sub {
        margin: 0 auto; font: 400 20px/1.3 'Hanken Grotesk', sans-serif; color: var(--muted); max-width: 560px;
        text-wrap: balance;
    }
    .prompts-wrap { padding: 40px 40px 0; }

    /* 2x2 prompt grid: a plain CSS grid on the buttons' own container, so it stays 2x2
       at any width regardless of Streamlit's own column-stacking (st.columns restacks
       to one-per-row below its own width breakpoint, which we don't want here). */
    .st-key-chips_grid {
        display: grid !important; grid-template-columns: 1fr 1fr; gap: 16px;
    }
    div[data-testid="stButton"] button {
        background: #fff; border: 1px solid rgba(43, 35, 32, .1); border-radius: 14px;
        padding: 20px 22px; font: 400 20px/1.3 'Hanken Grotesk', sans-serif; color: var(--muted);
        transition: all .15s; width: 100%;
    }
    div[data-testid="stButton"] button:hover {
        border-color: var(--rust); box-shadow: 0 6px 18px -10px rgba(142, 68, 61, .5); transform: translateY(-1px);
        color: var(--ink);
    }

    /* ---- Transcript ---- */
    .transcript { padding: 28px 40px 6px; }

    /* The question: a subtle tinted pill (not a full box) so it reads as distinct
       from the answer below it without competing for attention. */
    .turn-you-row { text-align: right; margin-bottom: 18px; }
    .turn-you {
        font: 600 12px 'Hanken Grotesk', sans-serif; color: var(--muted);
        text-transform: uppercase; letter-spacing: .06em; margin-bottom: 4px;
    }
    .turn-you-text {
        display: inline-block; text-align: left; max-width: 85%;
        background: rgba(142, 68, 61, .07); border-radius: 12px; padding: 10px 16px;
        font: 400 17px/1.3 'Hanken Grotesk', sans-serif; color: var(--ink);
    }

    /* The answer: a proper chatbox, so it's unmistakably a separate block from the question. */
    .turn-parnika-box {
        background: #fff; border: 1px solid rgba(43, 35, 32, .08); border-radius: 14px;
        padding: 20px 22px; margin-bottom: 26px; max-width: 85%;
        box-shadow: 0 10px 30px -22px rgba(43, 35, 32, .3);
    }
    .turn-parnika-text { font: 400 17px/1.3 'Hanken Grotesk', sans-serif; color: var(--ink); }

    /* ---- Thinking indicator ---- */
    .thinking {
        display: inline-block; font: 400 17px/1.3 'Hanken Grotesk', sans-serif; color: var(--muted);
        background: #fff; border: 1px solid rgba(43, 35, 32, .08); border-radius: 14px;
        padding: 20px 22px; margin-bottom: 26px;
    }
    .thinking .dot { animation: think-blink 1.4s infinite both; }
    .thinking .dot:nth-child(2) { animation-delay: .2s; }
    .thinking .dot:nth-child(3) { animation-delay: .4s; }
    @keyframes think-blink { 0%, 80%, 100% { opacity: .2; } 40% { opacity: 1; } }
    @media (prefers-reduced-motion: reduce) { .thinking .dot { animation: none; opacity: 1; } }

    /* ---- Input bar ---- */
    .inputwrap { padding: 14px 40px 30px; }
    div[data-testid="stTextInput"] input {
        border: none !important; box-shadow: none !important; font: 400 17px 'Hanken Grotesk', sans-serif;
        color: var(--ink); padding: 12px 0 12px 22px !important; background: transparent;
    }
    div[data-testid="stTextInputRootElement"] {
        background: #fff !important; border: 1px solid rgba(43, 35, 32, .14) !important; border-radius: 18px !important;
        box-shadow: 0 10px 30px -18px rgba(43, 35, 32, .4);
    }
    div[data-testid="stTextInputRootElement"] > div { background: transparent !important; }
    div[data-testid="stFormSubmitButton"] button {
        width: 50px; height: 50px; border-radius: 13px; border: none; background: var(--rust);
        color: #fff; font-size: 21px; padding: 0;
    }
    div[data-testid="stFormSubmitButton"] button:hover { background: var(--rust-dark); color: #fff; }

    /* Send button sits beside the input via plain flexbox on our own container -- not
       st.columns, so Streamlit's own column-stacking (which only applies to its
       stHorizontalBlock/stColumn components) can never touch this row. align-items:
       center vertically aligns the button against the input's actual rendered height,
       which is more robust than a hardcoded top-offset guess. */
    .st-key-ask_row { display: flex !important; flex-direction: row !important; align-items: center; gap: 8px; }
    .st-key-ask_row [data-testid="stWidgetLabel"] { display: none !important; }
    .st-key-ask_row [data-testid="stElementContainer"]:first-child { flex: 1 1 auto; min-width: 0; }
    .st-key-ask_row [data-testid="stElementContainer"]:has(div[data-testid="stFormSubmitButton"]) { flex: 0 0 auto; }

    /* Streamlit's built-in "Press Enter to submit form" hint: relabel it and fix its
       vertical alignment (its native `top` offset assumes a visible label, which we
       collapse, leaving it a few pixels too low). */
    [data-testid="InputInstructions"] { top: 50% !important; transform: translateY(-50%); }
    [data-testid="InputInstructions"] span { display: none; }
    [data-testid="InputInstructions"]::after {
        content: "Press Enter to send";
        font: 400 12px 'Hanken Grotesk', sans-serif; color: var(--muted);
    }

    /* ---- Mobile: keep a visible offset from the screen edge, scale text/padding down ---- */
    @media (max-width: 640px) {
        /* Vertical centering stays on (via 100dvh above, which tracks the *visible*
           viewport and shrinks automatically when the on-screen keyboard opens) so short
           content doesn't leave a dead gap, without the input bar getting pushed off
           screen once the keyboard is up. */
        .block-container { width: calc(100% - 32px); margin: 16px auto; min-height: calc(100dvh - 32px); }

        .topbar { padding: 16px 18px; }
        .wordmark { font-size: 15px; }
        .navlink { font-size: 12px; padding: 8px 14px; }

        .center { padding: 28px 20px 6px; }
        .center h1 { font-size: 30px; }
        .center .sub { font-size: 15px; }
        .prompts-wrap { padding: 24px 20px 0; }

        div[data-testid="stButton"] button { padding: 14px 14px; font-size: 15px; }

        .transcript { padding: 18px 20px 4px; }
        .turn-you-text, .turn-parnika-text, .thinking { font-size: 15px; }
        .turn-you-text, .turn-parnika-box, .thinking { max-width: 100%; padding: 14px 16px; }

        .inputwrap { padding: 10px 20px 20px; }
        div[data-testid="stTextInput"] input { font-size: 15px; padding: 10px 0 10px 16px !important; }
        div[data-testid="stFormSubmitButton"] button { width: 42px; height: 42px; font-size: 17px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Topbar
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="topbar">
        <div class="brand">
            <span class="wordmark">Ask Parnika</span>
        </div>
        <a class="navlink" href="{LINKEDIN_URL}" target="_blank" rel="noopener">LinkedIn</a>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.getenv("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY not found. Add it to your .env file (locally) or app secrets (on Streamlit Cloud).")
    st.stop()


@st.cache_resource
def get_client():
    return OpenAI()


@st.cache_resource
def get_index(index_mtime):
    return load_index()


def _current_index_mtime():
    try:
        return os.path.getmtime("index.json")
    except OSError:
        return None


client = get_client()
index = get_index(_current_index_mtime())
spend = load_spend()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

awaiting_reply = bool(st.session_state.messages) and st.session_state.messages[-1]["role"] == "user"

# ---------------------------------------------------------------------------
# Hero + suggested prompts (only before the first question) / transcript (after),
# grouped in one container so it can be vertically centered under the topbar.
# ---------------------------------------------------------------------------
with st.container(key="main_area"):
    if not st.session_state.messages:
        st.markdown(
            """
            <div class="center">
                <h1>Hi, I'm Parnika.</h1>
                <p class="sub">A creative marketer working on the intersection of content, analytics and AI.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="prompts-wrap">', unsafe_allow_html=True)
        with st.container(key="chips_grid"):
            for q in EXAMPLE_QUESTIONS:
                if st.button(q, key=f"chip-{q}", use_container_width=True):
                    st.session_state.pending_question = q
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown('<div class="transcript">', unsafe_allow_html=True)
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(
                    f'<div class="turn-you-row"><div class="turn-you">You</div>'
                    f'<div class="turn-you-text">{message["content"]}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="turn-parnika-box"><div class="turn-parnika-text">{message["content"]}</div></div>',
                    unsafe_allow_html=True,
                )

        if awaiting_reply:
            # This renders (and reaches the browser) before the blocking answer() call below,
            # so the user sees feedback immediately instead of a frozen-looking page.
            st.markdown(
                '<div class="thinking">Parnika is thinking'
                '<span class="dot">.</span><span class="dot">.</span><span class="dot">.</span></div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # ---------------------------------------------------------------------------
    # Input
    # ---------------------------------------------------------------------------
    cap_reached = spend["total_spent"] >= SPEND_CAP

    question = None
    if not awaiting_reply:
        st.markdown('<div class="inputwrap">', unsafe_allow_html=True)
        if cap_reached:
            st.warning(
                f"Spend cap of ${SPEND_CAP:.2f} reached (current: ${spend['total_spent']:.4f}). "
                "The bot will not respond further. Reset spend.json to continue."
            )
        else:
            with st.form("ask_form", clear_on_submit=True, border=False):
                with st.container(key="ask_row"):
                    typed = st.text_input(
                        "Ask", placeholder="Ask Parnika a question…", label_visibility="collapsed"
                    )
                    submitted = st.form_submit_button("↑")
            if submitted and typed:
                question = typed
            elif st.session_state.pending_question:
                question = st.session_state.pending_question
        st.markdown("</div>", unsafe_allow_html=True)

if question:
    # Show the question (and the thinking indicator above) immediately; the actual
    # answer() call happens on the rerun this triggers, not in this same pass.
    st.session_state.pending_question = None
    st.session_state.messages.append({"role": "user", "content": question})
    st.rerun()

if awaiting_reply:
    pending_question = st.session_state.messages[-1]["content"]
    try:
        reply = answer(client, spend, index, pending_question)
    except SpendCapReached as e:
        reply = (
            f"Spend cap of ${SPEND_CAP:.2f} reached (current: ${e.args[0]:.4f}). "
            "The bot will not respond further. Reset spend.json to continue."
        )
    except Exception as e:
        reply = f"[error: {e}]"

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
