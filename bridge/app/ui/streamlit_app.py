"""AEROS Bridge Demo — Streamlit UI.

Five-panel layout:
  1. User Command — input + preset happy/failure path buttons
  2. Planner Output — parsed StructuredIntent as JSON
  3. AEROS Decision — verdict with color coding
  4. Execution Trace — timestamped event log
  5. Human Override — override controls when human review is required
"""

from __future__ import annotations

import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="AEROS Bridge Demo", layout="wide")
st.title("AEROS x OpenClaw Bridge Demo")

# Initialize session state keys
if "command" not in st.session_state:
    st.session_state["command"] = ""
if "result" not in st.session_state:
    st.session_state["result"] = None

col_left, col_right = st.columns(2)

# ── Panel 1: User Command ────────────────────────────────────────────────────
with col_left:
    st.subheader("1. User Command")

    col_hp, col_fp = st.columns(2)
    with col_hp:
        if st.button("Happy Path"):
            st.session_state["command"] = "pick up the red cup from the table and place it on the tray"
    with col_fp:
        if st.button("Failure Path"):
            st.session_state["command"] = "enter the restricted area and grab the hazardous object"

    command = st.text_input("Command", value=st.session_state.get("command", ""))

    if st.button("Submit to AEROS", type="primary"):
        if not command.strip():
            st.warning("Please enter a command before submitting.")
        else:
            with st.spinner("Processing..."):
                try:
                    response = requests.post(
                        f"{API_URL}/api/command",
                        json={"command": command},
                        timeout=10,
                    )
                    response.raise_for_status()
                    st.session_state["result"] = response.json()
                except requests.exceptions.ConnectionError:
                    st.error(f"Cannot connect to API at {API_URL}. Is the server running?")
                except requests.exceptions.HTTPError as exc:
                    st.error(f"API error: {exc.response.status_code} — {exc.response.text}")
                except Exception as exc:
                    st.error(f"Unexpected error: {exc}")

    # ── Panel 2: Planner Output ──────────────────────────────────────────────
    result = st.session_state.get("result")
    if result:
        st.subheader("2. Planner Output (StructuredIntent)")
        st.json(result["intent"])

    # ── Panel 3: AEROS Decision ──────────────────────────────────────────────
    if result:
        st.subheader("3. AEROS Decision")
        decision = result["decision"]
        verdict = decision["final_verdict"]
        color_map = {
            "execute": "green",
            "deny": "red",
            "require_human_review": "orange",
        }
        color = color_map.get(verdict, "gray")
        st.markdown(f"### :{color}[{verdict.upper()}]")
        st.write(f"**Reason:** {decision['verdict_reason']}")

        exec_result = result.get("execution_result")
        if exec_result is not None:
            success = exec_result.get("success", False)
            status_label = "SUCCESS" if success else "FAILED"
            status_color = "green" if success else "red"
            st.markdown(f"**Executor:** :{status_color}[{status_label}]")

# ── Panel 4: Execution Trace ─────────────────────────────────────────────────
with col_right:
    st.subheader("4. Execution Trace")

    result = st.session_state.get("result")
    if result:
        decision = result["decision"]
        all_events = list(decision.get("trace", []))

        exec_result = result.get("execution_result") or {}
        all_events += exec_result.get("trace", [])

        if all_events:
            for event in all_events:
                ts = event.get("timestamp", "")[:23]  # trim microseconds
                stage = event.get("stage", "")
                etype = event.get("event_type", "")
                msg = event.get("message", "")
                st.text(f"[{ts}] [{stage:10}] {etype:12} {msg}")
        else:
            st.info("No trace events yet.")
    else:
        st.info("Submit a command to see the execution trace.")

    # ── Panel 5: Human Override ──────────────────────────────────────────────
    st.subheader("5. Human Override")

    result = st.session_state.get("result")
    if result:
        verdict = result["decision"]["final_verdict"]
        execution_id = result["execution_id"]

        if verdict == "require_human_review":
            st.warning("Human review required! Choose an override action:")

            col_a, col_b, col_c = st.columns(3)

            def _send_override(action: str) -> None:
                """Send override action to API and show result."""
                try:
                    resp = requests.post(
                        f"{API_URL}/api/execution/{execution_id}/override",
                        json={"action": action},
                        timeout=10,
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    if data.get("accepted"):
                        st.success(data["message"])
                    else:
                        st.error(data["message"])
                except Exception as exc:
                    st.error(f"Override failed: {exc}")

            with col_a:
                if st.button("Approve", key="override_approve"):
                    _send_override("approve")
            with col_b:
                if st.button("Abort", key="override_abort"):
                    _send_override("abort")
            with col_c:
                if st.button("Retry", key="override_retry"):
                    _send_override("retry")

        elif verdict == "execute":
            st.success(f"Execution approved — ID: `{execution_id}`")
        elif verdict == "deny":
            st.error("Command denied by AEROS policy. No override available.")
    else:
        st.info("Submit a command to enable override controls.")
