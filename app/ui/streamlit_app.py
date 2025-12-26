"""Streamlit UI for Agentic RAG Playbook."""

import json
import os
from pathlib import Path

import httpx
import streamlit as st

# Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Agentic RAG Playbook",
    page_icon="🤖",
    layout="wide",
)


def main():
    """Main Streamlit app."""
    st.title("🤖 Agentic RAG Playbook")
    st.markdown("**Production-ready Agentic RAG** with planning, verification, and structured responses")

    # Sidebar
    with st.sidebar:
        st.header("Navigation")
        page = st.radio("Select Page", ["💬 Chat", "📊 Traces", "⚙️ Settings"])
        st.divider()
        if st.button("🔄 Health Check"):
            check_health()

    if page == "💬 Chat":
        chat_page()
    elif page == "📊 Traces":
        traces_page()
    else:
        settings_page()


def chat_page():
    """Chat interface."""
    st.header("💬 Chat with Agent")

    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander("📚 Citations"):
                    for c in msg["citations"]:
                        st.markdown(f"- **{c['source']}**: {c['snippet'][:100]}...")

    # Chat input
    if prompt := st.chat_input("Ask a question..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = query_agent(prompt)

            if response:
                st.markdown(response.get("response", "No response"))

                # Show citations
                citations = response.get("citations", [])
                if citations:
                    with st.expander("📚 Citations"):
                        for c in citations:
                            st.markdown(f"- **{c['source']}**: {c.get('snippet', '')[:100]}...")

                # Show clarifying questions if any
                if response.get("clarifying_questions"):
                    st.info("**Clarifying Questions:**\n" + "\n".join(
                        f"- {q}" for q in response["clarifying_questions"]
                    ))

                # Show run info
                with st.expander("ℹ️ Run Info"):
                    st.json({
                        "run_id": response.get("run_id"),
                        "loop_count": response.get("loop_count"),
                        "phase": response.get("phase"),
                    })

                # Save to session
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response.get("response", ""),
                    "citations": citations,
                })
            else:
                st.error("Failed to get response from agent")


def traces_page():
    """Traces viewer."""
    st.header("📊 Agent Traces")

    # Get runs list
    runs = get_runs()

    if not runs:
        st.info("No runs found. Send a query first!")
        return

    # Runs list
    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Runs")
        selected_run = None
        for run in runs[:20]:
            status = "✅" if run.get("completed") else "⏳"
            if run.get("has_error"):
                status = "❌"
            if st.button(
                f"{status} {run['query'][:30]}...",
                key=run["run_id"],
                use_container_width=True,
            ):
                selected_run = run["run_id"]
                st.session_state.selected_run = selected_run

    with col2:
        run_id = st.session_state.get("selected_run")
        if run_id:
            show_run_details(run_id)


def show_run_details(run_id: str):
    """Show details of a specific run."""
    st.subheader("Run Details")
    details = get_run_details(run_id)

    if not details:
        st.error("Failed to load run details")
        return

    st.markdown(f"**Query:** {details.get('query', 'N/A')}")
    st.markdown(f"**Phase:** {details.get('phase', 'N/A')}")
    st.markdown(f"**Loops:** {details.get('loop_count', 0)}")

    # Steps
    st.subheader("Steps")
    for step in details.get("steps", []):
        with st.expander(f"📍 {step['phase'].upper()} - {step.get('duration_ms', 0):.0f}ms"):
            st.json(step.get("input_data", {}))
            st.json(step.get("output_data", {}))

    # Response
    if details.get("response"):
        st.subheader("Response")
        st.markdown(details["response"])


def settings_page():
    """Settings page."""
    st.header("⚙️ Settings")

    st.subheader("API Configuration")
    st.code(f"API URL: {API_BASE_URL}")

    st.subheader("Ingest Documents")
    if st.button("📥 Ingest Sample Documents"):
        with st.spinner("Ingesting..."):
            result = ingest_documents()
            if result and result.get("success"):
                st.success(f"Ingested {result['documents_loaded']} documents, {result['chunks_created']} chunks")
            else:
                st.error(f"Ingestion failed: {result.get('message', 'Unknown error')}")


def query_agent(query: str) -> dict | None:
    """Query the agent API."""
    try:
        response = httpx.post(
            f"{API_BASE_URL}/query",
            json={"query": query},
            timeout=120,
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return None


def get_runs() -> list:
    """Get list of runs."""
    try:
        response = httpx.get(f"{API_BASE_URL}/runs", timeout=10)
        response.raise_for_status()
        return response.json().get("runs", [])
    except Exception:
        return []


def get_run_details(run_id: str) -> dict | None:
    """Get run details."""
    try:
        response = httpx.get(f"{API_BASE_URL}/runs/{run_id}", timeout=10)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def ingest_documents() -> dict | None:
    """Trigger document ingestion."""
    try:
        response = httpx.post(f"{API_BASE_URL}/ingest", json={}, timeout=60)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"success": False, "message": str(e)}


def check_health():
    """Check API health."""
    try:
        response = httpx.get(f"{API_BASE_URL}/health", timeout=5)
        response.raise_for_status()
        data = response.json()
        st.sidebar.success(f"✅ Healthy\nLLM: {data['llm_provider']}\nDocs: {data['documents_indexed']}")
    except Exception as e:
        st.sidebar.error(f"❌ Unhealthy: {e}")


if __name__ == "__main__":
    main()
