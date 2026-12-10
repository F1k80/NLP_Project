"""Local Streamlit interface for the fictional ticket walkthrough."""

from html import escape
import os

import streamlit as st

from gateway.core import Action
from gateway.pilot import SAMPLE_TURNS, TicketPreview


def display_text(text):
    st.markdown(
        '<div dir="auto" style="white-space:pre-wrap;overflow-wrap:anywhere;'
        'margin:.25rem 0 .75rem">' + escape(text) + "</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model(base, adapter):
    from gateway.contextual import LocalQwen

    return LocalQwen(base, adapter)


def reset_ticket():
    base = os.environ.get("NLP_GATEWAY_MODEL_DIR")
    adapter = os.environ.get("NLP_GATEWAY_ADAPTER_DIR")
    if adapter and not base:
        st.session_state.model_error = "Set NLP_GATEWAY_MODEL_DIR for the selected adapter."
        return
    try:
        if base:
            from gateway.contextual import ContextualAnalyzer

            model = load_model(base, adapter)
            ticket = TicketPreview(ContextualAnalyzer(model.generate), model.token_count)
        else:
            ticket = TicketPreview()
    except (ImportError, OSError, RuntimeError, ValueError):
        st.session_state.model_error = "The local model could not be loaded. Check the paths and Python packages."
        return
    st.session_state.model_error = None
    st.session_state.ticket = ticket
    st.session_state.messages = []
    st.session_state.sample_language = None
    st.session_state.manual_turn = False


def add_message(role, text, language):
    result = st.session_state.ticket.submit(role, text, language)
    st.session_state.messages.append((role, text, result))


def main():
    st.set_page_config(page_title="Customer Support Privacy Gateway", layout="wide")
    if "ticket" not in st.session_state:
        reset_ticket()

    st.title("Customer Support Privacy Gateway")
    if st.session_state.model_error:
        st.error(st.session_state.model_error)
        return
    if os.environ.get("NLP_GATEWAY_MODEL_DIR"):
        st.caption("Local Qwen hybrid preview · Template replies · Fictional tickets only")
    else:
        st.caption("Offline rules preview · Fictional tickets only")

    with st.sidebar:
        language = st.radio(
            "Reply language", ("en", "ar"),
            format_func={"en": "English", "ar": "العربية"}.get,
            disabled=st.session_state.sample_language is not None,
        )
        st.button("New ticket", on_click=reset_ticket, width="stretch")
        index = len(st.session_state.messages)
        limit = len(SAMPLE_TURNS[language])
        if st.button(
            "Add next example message",
            disabled=st.session_state.manual_turn or index >= limit or st.session_state.ticket.thread.review_locked,
            width="stretch",
        ):
            st.session_state.sample_language = language
            add_message(*SAMPLE_TURNS[language][index], language)
            st.rerun()
        st.caption(f"{index}/4 messages")

    local, protected = st.columns(2, gap="large")
    with local:
        st.subheader("Local ticket")
        messages = st.session_state.messages
        for role, text, result in messages:
            with st.chat_message("user" if role == "customer" else "assistant"):
                st.caption("Customer" if role == "customer" else "Support employee")
                display_text(text)
            if result.decision.question:
                with st.chat_message("assistant"):
                    st.caption("Clarification")
                    display_text(result.decision.question)

        if len(messages) < 4 and not st.session_state.ticket.thread.review_locked:
            with st.form("ticket_turn", clear_on_submit=True):
                role = st.selectbox(
                    "Message from", ("customer", "employee"),
                    format_func={"customer": "Customer", "employee": "Support employee"}.get,
                )
                message = st.text_area("Message", max_chars=2048, height=90)
                submitted = st.form_submit_button("Process message", type="primary")
            if submitted:
                if message.strip():
                    st.session_state.manual_turn = True
                    add_message(role, message, language)
                    st.rerun()
                else:
                    st.error("Enter a message to continue.")

    with protected:
        st.subheader("Protected view")
        if not messages:
            st.caption("Add a message to see the detected fields and placeholders.")
            return
        latest = messages[-1][2]
        decision = latest.decision
        if decision.action == Action.READY:
            st.success("Ready for drafting")
            st.caption("Active order placeholder")
            st.code(decision.protected_payload["order_ref_token"], language=None)
        elif decision.action == Action.NEED_INFO:
            st.warning("Waiting for required information")
        else:
            st.error("Manual review required")
            st.caption(decision.reason)

        with st.expander("Protected message history", expanded=True):
            for role, _, result in messages:
                if result.masked_message is not None:
                    st.caption("Customer" if role == "customer" else "Support employee")
                    display_text(result.masked_message)
        if latest.restored:
            st.caption("Draft with placeholders")
            display_text(latest.protected_reply)
            st.subheader("Restored locally")
            display_text(latest.restored["reply"])


if __name__ == "__main__":
    main()
