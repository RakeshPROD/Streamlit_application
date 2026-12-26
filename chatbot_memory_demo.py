"""A single chat interface for teaching prompt agents, tools, and skills."""

import re
import time
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq, GroqError
from streamlit.runtime.uploaded_file_manager import UploadedFile

from agents.log_analysis_agent import run_log_analysis
from agents.weather_chat_agent import is_weather_question, run_weather_chat
from agents.news_chat_agent import is_news_question, run_news_chat
from agents.excel_chat_agent import (
    OUTPUT_DIRECTORY,
    OUTPUT_WORKBOOK,
    find_desktop_workbook,
    join_result_tables,
    load_workbook,
    prepare_joined_output,
    run_excel_chat,
)
from tools.secrets import get_secret


load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-120b"
AGENT_MENTION = "@log-analyst"
MAX_LOG_CHARS = 100_000
JOIN_OPTIONS = {
    "Right outer join": "right",
    "Inner join": "inner",
    "Left outer join": "left",
    "Left anti join": "left_anti",
    "Right anti join": "right_anti",
}


def _new_conversation() -> str:
    conversation_id = uuid.uuid4().hex
    st.session_state["conversations"][conversation_id] = {
        "title": "New chat",
        "updated_at": time.time_ns(),
        "messages": [],
        "excel_messages": [],
    }
    st.session_state["active_conversation_id"] = conversation_id
    return conversation_id


def _conversation_title(question: str, filenames: list[str]) -> str:
    title = re.sub(r"@log-analyst\b", "", question, flags=re.IGNORECASE).strip()
    if not title and filenames:
        title = filenames[0]
    if not title:
        title = "New chat"
    title = " ".join(title.split())
    return title if len(title) <= 38 else title[:35].rstrip() + "..."


def _initialize_conversations() -> None:
    if "conversations" not in st.session_state:
        previous_history = st.session_state.pop("chat_history", [])
        st.session_state["conversations"] = {}
    else:
        previous_history = []
        for conversation in st.session_state["conversations"].values():
            conversation.setdefault("excel_messages", [])

    if previous_history:
        conversation_id = uuid.uuid4().hex
        first_user_message = next(
            (message["content"] for message in previous_history if message["role"] == "user"),
            "",
        )
        st.session_state["conversations"][conversation_id] = {
            "title": _conversation_title(first_user_message, []),
            "updated_at": time.time_ns(),
            "messages": previous_history,
            "excel_messages": [],
        }
        st.session_state["active_conversation_id"] = conversation_id
    elif not st.session_state["conversations"]:
        _new_conversation()
    elif st.session_state.get("active_conversation_id") not in st.session_state["conversations"]:
        latest_id = max(
            st.session_state["conversations"],
            key=lambda key: st.session_state["conversations"][key]["updated_at"],
        )
        st.session_state["active_conversation_id"] = latest_id


def _read_chat_files(files: list[UploadedFile]) -> tuple[str, list[str], bool]:
    file_contents = []
    filenames = []
    for uploaded_file in files:
        filename = uploaded_file.name
        content = uploaded_file.getvalue().decode("utf-8-sig")
        filenames.append(filename)
        file_contents.append("### {}\n{}".format(filename, content))

    combined = "\n\n".join(file_contents)
    truncated = len(combined) > MAX_LOG_CHARS
    if truncated:
        combined = combined[:MAX_LOG_CHARS]
        combined += "\n\n[Input truncated for this classroom demo.]"
    return combined, filenames, truncated


def _run_chatbot(
    question: str,
    attached_logs: str,
    api_key: str,
    model: str,
    history: list[dict[str, object]],
) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        *[
            {"role": message["role"], "content": message["content"]}
            for message in history
        ],
    ]
    user_content = question
    if attached_logs:
        user_content += "\n\nAttached log file contents:\n{}".format(attached_logs)
    messages.append({"role": "user", "content": user_content})
    response = Groq(api_key=api_key).chat.completions.create(
        model=model,
        messages=messages,
        max_completion_tokens=1200,
        **(
            {"reasoning_effort": "low"}
            if model.startswith("openai/gpt-oss")
            else {}
        ),
    )
    return response.choices[0].message.content or ""


def _render_chat_history() -> None:
    active_id = st.session_state["active_conversation_id"]
    messages = st.session_state["conversations"][active_id]["messages"]
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("files"):
                st.caption("Attached: {}".format(", ".join(message["files"])))
            if message.get("tools_used"):
                st.caption(
                    "Tools used for this answer: {}".format(
                        ", ".join(message["tools_used"])
                    )
                )


def _render_excel_history() -> None:
    active_id = st.session_state["active_conversation_id"]
    messages = st.session_state["conversations"][active_id]["excel_messages"]
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def _render_excel_workspace(api_key: str, model: str) -> None:
    uploaded_workbook = st.file_uploader(
        "Upload a workbook",
        type=["xlsx"],
        key="excel_workbook_upload",
    )
    if uploaded_workbook is None:
        st.info("Upload an Excel workbook with the required sheets to continue.")
        return

    source_file = OUTPUT_DIRECTORY / (
        "uploaded_" + Path(uploaded_workbook.name).name
    )
    source_file.write_bytes(uploaded_workbook.getvalue())
    st.success("Source accepted: {}".format(uploaded_workbook.name))

    selected_join_label = st.selectbox(
        "Join result",
        options=list(JOIN_OPTIONS),
        index=0,
        key="excel_join_label",
    )
    selected_join = JOIN_OPTIONS[selected_join_label]

    try:
        source_file, joined = prepare_joined_output(
            selected_join,
            source_file=source_file,
        )
        result_tables = join_result_tables(load_workbook(source_file))
    except (FileNotFoundError, ValueError, ImportError, OSError) as error:
        st.error(str(error))
        return

    summary_left, summary_right = st.columns(2)
    summary_left.metric(f"{selected_join_label} rows", len(joined))
    summary_right.metric("Output tabs", "4 join + Original sheets")

    with st.expander("Preview common data"):
        st.dataframe(
            joined.head(100),
            alt="Preview of the currently selected joined workbook data",
        )

    left_tab, right_tab, left_anti_tab, right_anti_tab = st.tabs(
        ["Left Join", "Right Join", "Left Anti Join", "Right Anti Join"]
    )
    with left_tab:
        st.dataframe(
            result_tables["Left_Join"].head(100),
            alt="Rows produced by the left outer join",
        )
    with right_tab:
        st.dataframe(
            result_tables["Right_Join"].head(100),
            alt="Rows produced by the right outer join",
        )
    with left_anti_tab:
        st.dataframe(
            result_tables["Left_Anti"].head(100),
            alt="Rows unmatched on the left side of join relationships",
        )
    with right_anti_tab:
        st.dataframe(
            result_tables["Right_Anti"].head(100),
            alt="Rows unmatched on the right side of join relationships",
        )

    with open(OUTPUT_WORKBOOK, "rb") as workbook:
        st.download_button(
            "Download joined workbook",
            workbook,
            file_name="common_join_output.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/download:",
        )

    _render_excel_history()
    question = st.chat_input(
        "Ask about the joined workbook",
        key="excel_chat_input",
    )
    if not question:
        return
    if not api_key:
        st.error("Set GROQ_API_KEY in the environment or in a .env file.")
        return

    active_id = st.session_state["active_conversation_id"]
    conversation = st.session_state["conversations"][active_id]
    conversation["excel_messages"].append(
        {"role": "user", "content": question}
    )
    try:
        with st.spinner("Analyzing workbook data..."):
            result = run_excel_chat(
                question,
                api_key,
                model,
                join_type=selected_join,
                source_file=source_file,
            )
        answer = result["answer"]
    except (GroqError, RuntimeError, ValueError, FileNotFoundError, OSError) as error:
        answer = "Could not complete the workbook analysis: {}".format(error)

    conversation["excel_messages"].append(
        {"role": "assistant", "content": answer}
    )
    conversation["updated_at"] = time.time_ns()
    if conversation["title"] == "New chat":
        conversation["title"] = _conversation_title(question, [])
    st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="AI assistant workspace",
        page_icon=":material/chat:",
    )
    _initialize_conversations()
    api_key = get_secret("GROQ_API_KEY")
    model = DEFAULT_MODEL
    st.session_state.setdefault("workspace_screen", "Chat")

    with st.sidebar:
        st.title("AI assistant")
        st.segmented_control(
            "Workspace",
            options=["Chat", "Workbook"],
            key="workspace_screen",
        )
        if st.button("New chat", width="stretch"):
            _new_conversation()
            st.rerun()

        conversations = sorted(
            (
                (conversation_id, conversation)
                for conversation_id, conversation in st.session_state["conversations"].items()
                if conversation["messages"] or conversation["excel_messages"]
            ),
            key=lambda item: item[1]["updated_at"],
            reverse=True,
        )
        for conversation_id, conversation in conversations:
            if st.button(
                conversation["title"],
                key="conversation_{}".format(conversation_id),
                type=(
                    "primary"
                    if conversation_id == st.session_state["active_conversation_id"]
                    else "secondary"
                ),
                width="stretch",
            ):
                st.session_state["active_conversation_id"] = conversation_id
                st.rerun()

    if st.session_state["workspace_screen"] == "Workbook":
        _render_excel_workspace(api_key, model)
        return

    _render_chat_history()

    chat_input = st.chat_input(
        "Message...",
        accept_file=True,
        file_type=["log", "txt"],
        max_upload_size=2,
    )
    if chat_input is None:
        return

    question = chat_input.text.strip()
    original_question = question
    uploaded_files = chat_input.files
    if not question and not uploaded_files:
        return
    if not api_key:
        st.error("Set GROQ_API_KEY in the environment or in a .env file.")
        return
    if not model:
        st.error("Set DEFAULT_MODEL in chatbot_memory_demo.py.")
        return

    if not question:
        question = "Please analyze the attached log file."
    is_agent_request = re.search(
        r"@log-analyst\b", question, flags=re.IGNORECASE
    ) is not None
    is_weather_request = is_weather_question(question)
    is_news_request = is_news_question(question)
    agent_request = re.sub(
        r"@log-analyst\b", "", question, flags=re.IGNORECASE
    ).strip()
    if is_agent_request and not agent_request:
        agent_request = "Analyze the attached log file and explain the important findings."

    try:
        attached_logs, filenames, truncated = _read_chat_files(uploaded_files)
    except UnicodeDecodeError as error:
        st.error("Could not read the attached file as UTF-8 text: {}".format(error))
        return

    if truncated:
        attached_logs += "\n\n[Only the first {:,} characters were included.]".format(
            MAX_LOG_CHARS
        )

    try:
        with st.spinner("Thinking..."):
            tools_used = []
            if is_news_request:
                active_id = st.session_state["active_conversation_id"]
                history = st.session_state["conversations"][active_id]["messages"]
                result = run_news_chat(
                    question=question,
                    api_key=api_key,
                    model=model,
                    history=history,
                    attached_context=attached_logs,
                )
                answer = result["answer"]
                tools_used = result["tools_used"]
            elif is_weather_request:
                active_id = st.session_state["active_conversation_id"]
                history = st.session_state["conversations"][active_id]["messages"]
                result = run_weather_chat(
                    question=question,
                    api_key=api_key,
                    model=model,
                    history=history,
                    attached_context=attached_logs,
                )
                answer = result["answer"]
                tools_used = result["tools_used"]
            elif is_agent_request:
                result = run_log_analysis(
                    log_text=attached_logs,
                    user_request=agent_request,
                    api_key=api_key,
                    model=model,
                )
                answer = result["summary"]
                tools_used = list(result["tool_results"])
            else:
                active_id = st.session_state["active_conversation_id"]
                history = st.session_state["conversations"][active_id]["messages"]
                answer = _run_chatbot(
                    question, attached_logs, api_key, model, history
                )
    except GroqError as error:
        st.error("Groq request failed: {}".format(error))
        return
    except (RuntimeError, ValueError) as error:
        st.error("Agent failed: {}".format(error))
        return

    if not answer.strip():
        st.warning("The model returned an empty answer. Try another message.")
        return

    active_id = st.session_state["active_conversation_id"]
    conversation = st.session_state["conversations"][active_id]
    if not conversation["messages"]:
        conversation["title"] = _conversation_title(original_question, filenames)
    conversation["messages"].append(
        {"role": "user", "content": question, "files": filenames}
    )
    conversation["messages"].append(
        {"role": "assistant", "content": answer, "tools_used": tools_used}
    )
    conversation["updated_at"] = time.time_ns()
    st.rerun()


if __name__ == "__main__":
    main()
