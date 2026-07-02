import streamlit as st
import time
from moe_backend import run_spegam

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="SPEGAM (MoE) — Adaptive Research Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==========================================
# CUSTOM CSS  — dark editorial theme (with a subtle color shift for MoE)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

/* ---------- GLOBAL ---------- */
html, body, [class*="css"] {
    background-color: #0c0c0f !important;
    color: #e8e6e0 !important;
    font-family: 'DM Sans', sans-serif;
}
.stApp { background: #0c0c0f; }

/* ---------- HEADER ---------- */
.spegam-header {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    border-bottom: 1px solid #1e1e24;
    margin-bottom: 2rem;
}
.spegam-header h1 {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #e8e6e0 30%, #ff6f91 100%); /* Pink tint to distinguish MoE app */
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.spegam-header p {
    color: #666;
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}

/* ---------- INPUT SECTION ---------- */
.stTextInput > div > div > input {
    background: #131317 !important;
    border: 1px solid #2a2a35 !important;
    border-radius: 10px !important;
    color: #e8e6e0 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 1rem !important;
    padding: 0.85rem 1rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: #ff6f91 !important;
    box-shadow: 0 0 0 2px rgba(255,111,145,0.15) !important;
}
.stButton > button {
    background: linear-gradient(135deg, #ff6f91, #e94e77) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.95rem !important;
    padding: 0.75rem 2rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ---------- SECTION LABELS ---------- */
.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #ff6f91;
    margin-bottom: 0.75rem;
    margin-top: 1.8rem;
}

/* ---------- PLAN CARDS ---------- */
.plan-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.5rem;
}
.plan-card {
    background: #131317;
    border: 1px solid #1e1e2a;
    border-radius: 12px;
    padding: 1rem 1.1rem;
    position: relative;
    transition: border-color 0.3s;
}
.plan-card.active  { border-color: #ff6f91; background: #16151f; }
.plan-card.done    { border-color: #22c55e; }
.plan-card.pending { border-color: #1e1e2a; }
.plan-card-num {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: #444;
    margin-bottom: 0.35rem;
    letter-spacing: 0.1em;
}
.plan-card-step {
    font-size: 0.87rem;
    font-weight: 500;
    color: #e8e6e0;
    line-height: 1.4;
    margin-bottom: 0.5rem;
}
.plan-card-expected {
    font-size: 0.75rem;
    color: #666;
    font-style: italic;
    line-height: 1.4;
}
.plan-card-badge {
    display: inline-block;
    font-family: 'DM Mono', monospace;
    font-size: 0.6rem;
    padding: 0.15rem 0.5rem;
    border-radius: 999px;
    margin-top: 0.5rem;
}
.badge-active  { background: rgba(255,111,145,0.15); color: #ff6f91; }
.badge-done    { background: rgba(34,197,94,0.12);  color: #22c55e; }
.badge-pending { background: rgba(255,255,255,0.04); color: #444; }

/* ---------- EXECUTOR CONTAINER ---------- */
.executor-container {
    background: #0e0e12;
    border: 1px solid #1a1a22;
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.82rem;
    min-height: 120px;
    max-height: 380px;
    overflow-y: auto;
    line-height: 1.7;
    margin-bottom: 1.5rem;
}
.exec-thought {
    color: #a78bfa;
    margin: 0.2rem 0;
}
.exec-action {
    color: #38bdf8;
    margin: 0.2rem 0;
}
.exec-action-tool {
    color: #7dd3fc;
    font-weight: 500;
}
.exec-observation {
    color: #86efac;
    margin: 0.2rem 0 0.6rem;
    padding-left: 1rem;
    border-left: 2px solid #166534;
}
.exec-summary {
    background: rgba(255,111,145,0.06);
    border-left: 3px solid #ff6f91;
    padding: 0.4rem 0.8rem;
    color: #fda4af;
    margin: 0.5rem 0;
}
/* Style specifically for the MoE Router thought */
.exec-moe-router {
    background: rgba(234, 179, 8, 0.1);
    border-left: 3px solid #eab308;
    padding: 0.4rem 0.8rem;
    color: #fef08a;
    font-weight: bold;
    margin: 0.5rem 0;
}

/* ---------- FINAL ANSWER ---------- */
.final-answer-box {
    background: #0f0f14;
    border: 1px solid #2a2a38;
    border-radius: 14px;
    padding: 1.8rem 2rem;
    margin-top: 0.5rem;
}
.final-answer-box h1,
.final-answer-box h2,
.final-answer-box h3 {
    font-family: 'Syne', sans-serif;
    color: #e8e6e0;
}
.final-answer-box p, .final-answer-box li {
    color: #b8b5ad;
    line-height: 1.75;
}
.final-answer-box strong { color: #e8e6e0; }
.final-answer-box code {
    background: #1a1a22;
    padding: 0.1rem 0.4rem;
    border-radius: 4px;
    font-family: 'DM Mono', monospace;
    font-size: 0.85em;
    color: #ff6f91;
}

/* ---------- STATUS BAR ---------- */
.status-bar {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: #ff6f91;
    margin-bottom: 1rem;
    padding: 0.5rem 0.8rem;
    background: rgba(255,111,145,0.05);
    border-radius: 8px;
    border: 1px solid rgba(255,111,145,0.12);
}
.pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #ff6f91;
    animation: pulse 1.2s infinite;
    flex-shrink: 0;
}
@keyframes pulse {
    0%,100% { opacity: 1; transform: scale(1); }
    50%      { opacity: 0.4; transform: scale(0.75); }
}

/* ---------- HIDE STREAMLIT CHROME ---------- */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem !important; max-width: 1100px; }
</style>
""", unsafe_allow_html=True)


# ==========================================
# SESSION STATE DEFAULTS
# ==========================================
for k, v in {
    "running": False,
    "plan": [],
    "step_states": {},    # step_num -> "pending"|"active"|"done"
    "executor_log": [],   # list of HTML strings per step: {step_num, html}
    "final_answer": "",
    "status_msg": "",
    "current_step": 0,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ==========================================
# HELPERS
# ==========================================
def score_class(val: float) -> str:
    if val >= 0.5: return "score-high"
    if val >= 0.25: return "score-med"
    return "score-low"


def render_plan_cards():
    if not st.session_state.plan:
        return
    cols = st.columns(len(st.session_state.plan))
    for i, step in enumerate(st.session_state.plan):
        num = i + 1
        state = st.session_state.step_states.get(num, "pending")
        cls   = f"plan-card {state}"
        badge = (f'<span class="plan-card-badge badge-{state}">'
                 f'{"▶ running" if state=="active" else ("✓ done" if state=="done" else "· pending")}'
                 f'</span>')
        with cols[i]:
            st.markdown(f"""
<div class="{cls}">
  <div class="plan-card-num">STEP {num} / {len(st.session_state.plan)}</div>
  <div class="plan-card-step">{step["step"]}</div>
  <div class="plan-card-expected">{step["expected_obs"]}</div>
  {badge}
</div>""", unsafe_allow_html=True)


def executor_html_for_step(step_num: int) -> str:
    lines = [e["html"] for e in st.session_state.executor_log if e["step"] == step_num]
    return "".join(lines)


# ==========================================
# MAIN UI
# ==========================================
st.markdown("""
<div class="spegam-header">
  <h1>SPEGAM (MoE)</h1>
  <p>Agentic Mixture of Experts · Speculative Planning · Contrastive Synthesis</p>
</div>
""", unsafe_allow_html=True)

# Query input
col_input, col_btn = st.columns([5, 1])
with col_input:
    user_query = st.text_input(
        label="Search Query",
        placeholder="e.g. How to improve in DSA within 3 months",
        label_visibility="collapsed",
        key="query_input",
        disabled=st.session_state.running
    )
with col_btn:
    run_btn = st.button("Run Agent", disabled=st.session_state.running)

st.markdown("---", unsafe_allow_html=False)

# ---- STATUS BAR ----
status_placeholder = st.empty()
if st.session_state.status_msg:
    status_placeholder.markdown(
        f'<div class="status-bar"><div class="pulse-dot"></div>{st.session_state.status_msg}</div>',
        unsafe_allow_html=True
    )

# ---- PLAN CARDS ----
plan_placeholder = st.empty()

# ---- EXECUTOR AREA ----
exec_label_ph = st.empty()
exec_container_ph = st.empty()

# ---- FINAL ANSWER ----
answer_label_ph = st.empty()
answer_ph = st.empty()



# ==========================================
# RENDER HELPERS (called during & after run)
# ==========================================
def refresh_plan():
    with plan_placeholder.container():
        st.markdown('<div class="section-label">📋 Research Plan</div>', unsafe_allow_html=True)
        render_plan_cards()


def refresh_executor(active_step: int):
    exec_label_ph.markdown(
        f'<div class="section-label">⚙️ Executor Loop — Step {active_step}</div>',
        unsafe_allow_html=True
    )
    html = executor_html_for_step(active_step)
    exec_container_ph.markdown(
        f'<div class="executor-container">{html}</div>',
        unsafe_allow_html=True
    )


def refresh_answer():
    if st.session_state.final_answer:
        answer_label_ph.markdown(
            '<div class="section-label">💡 Final Answer</div>',
            unsafe_allow_html=True
        )
        answer_ph.markdown(
            f'<div class="final-answer-box">{st.session_state.final_answer}</div>',
            unsafe_allow_html=True
        )





# ==========================================
# RUN LOOP
# ==========================================
if run_btn and user_query.strip():
    # Reset state
    st.session_state.running      = True
    st.session_state.plan         = []
    st.session_state.step_states  = {}
    st.session_state.executor_log = []
    st.session_state.final_answer = ""
    st.session_state.current_step = 0
    st.session_state.status_msg   = "Initializing…"

    synthesis_accumulator = []
    active_step = 0

    for event in run_spegam(user_query.strip()):
        etype = event["type"]

        # ---- STATUS ----
        if etype == "status":
            st.session_state.status_msg = event["msg"]
            status_placeholder.markdown(
                f'<div class="status-bar"><div class="pulse-dot"></div>{event["msg"]}</div>',
                unsafe_allow_html=True
            )

        # ---- PLAN ----
        elif etype == "plan":
            st.session_state.plan = event["plan"]
            st.session_state.step_states = {i+1: "pending" for i in range(len(event["plan"]))}
            refresh_plan()

        # ---- STEP START ----
        elif etype == "step_start":
            active_step = event["step_num"]
            st.session_state.current_step = active_step
            st.session_state.step_states[active_step] = "active"
            # Mark earlier steps done
            for s in range(1, active_step):
                st.session_state.step_states[s] = "done"
            refresh_plan()
            st.session_state.status_msg = f"Executing step {active_step}: {event['intent']}"
            status_placeholder.markdown(
                f'<div class="status-bar"><div class="pulse-dot"></div>{st.session_state.status_msg}</div>',
                unsafe_allow_html=True
            )

        # ---- THOUGHT ----
        elif etype == "thought":
            text = event["text"]
            # Highlight MoE Routing thought
            if text.startswith("🧠 Routed to Expert:"):
                html_block = f'<div class="exec-moe-router">{text}</div>'
            else:
                html_block = f'<div class="exec-thought">💭 Thought: {text}</div>'
                
            st.session_state.executor_log.append({
                "step": event["step_num"],
                "html": html_block
            })
            refresh_executor(active_step)

        # ---- ACTION ----
        elif etype == "action":
            if event["tool"] == "finish":
                html = f'<div class="exec-summary">✅ Finish: {event["input"]}</div>'
            else:
                html = (f'<div class="exec-action">🔧 Action: '
                        f'<span class="exec-action-tool">{event["tool"]}</span>'
                        f'[{event["input"]}]</div>')
            st.session_state.executor_log.append({"step": event["step_num"], "html": html})
            refresh_executor(active_step)

        # ---- OBSERVATION ----
        elif etype == "observation":
            st.session_state.executor_log.append({
                "step": event["step_num"],
                "html": f'<div class="exec-observation">👁 {event["text"]}</div>'
            })
            refresh_executor(active_step)

        # ---- STEP DONE ----
        elif etype == "step_done":
            st.session_state.step_states[event["step_num"]] = "done"
            refresh_plan()
            refresh_executor(active_step)

        # ---- SUB-GOAL EVOLVED ----
        elif etype == "step_evolved":
            evolved_step_idx = event["step_num"] - 1
            if evolved_step_idx < len(st.session_state.plan):
                st.session_state.plan[evolved_step_idx]["step"] = event["new_intent"]
                st.session_state.plan[evolved_step_idx]["expected_obs"] = event["new_expected"]
                refresh_plan()
            
            st.session_state.executor_log.append({
                "step": active_step,
                "html": f'<div class="exec-action" style="background: rgba(255,111,145,0.1); border-color: #ff6f91;">'
                        f'🧬 <b>EVOLUTION:</b> Step {event["step_num"]} mutated to: {event["new_intent"]}</div>'
            })
            refresh_executor(active_step)

        # ---- SYNTHESIS STREAMING ----
        elif etype == "synthesis":
            synthesis_accumulator.append(event["text"])
            st.session_state.final_answer = "".join(synthesis_accumulator)
            answer_label_ph.markdown(
                '<div class="section-label">💡 Final Answer</div>',
                unsafe_allow_html=True
            )
            answer_ph.markdown(
                f'<div class="final-answer-box">{st.session_state.final_answer}</div>',
                unsafe_allow_html=True
            )

        # ---- ERROR ----
        elif etype == "error":
            st.error(event["msg"])

    # All done
    st.session_state.running     = False
    st.session_state.status_msg  = "✓ Research complete"
    status_placeholder.markdown(
        f'<div class="status-bar" style="color:#22c55e;border-color:rgba(34,197,94,0.2);background:rgba(34,197,94,0.04)">'
        f'<div class="pulse-dot" style="background:#22c55e;animation:none"></div>'
        f'Research complete</div>',
        unsafe_allow_html=True
    )

# Restore on page reload if state exists
else:
    if st.session_state.plan:
        refresh_plan()
    if st.session_state.current_step:
        refresh_executor(st.session_state.current_step)
    refresh_answer()
    if st.session_state.status_msg:
        status_placeholder.markdown(
            f'<div class="status-bar">{st.session_state.status_msg}</div>',
            unsafe_allow_html=True
        )
