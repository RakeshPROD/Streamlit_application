"""Interactive Streamlit chatbot for the joined Book1.xlsx workbook."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import GroqError
from tools.secrets import get_secret

from agents.excel_chat_agent import (
    OUTPUT_DIRECTORY,
    OUTPUT_WORKBOOK,
    join_result_tables,
    load_workbook,
)
from agents.excel_chat_agent import prepare_joined_output, run_excel_chat


load_dotenv()
DEFAULT_MODEL = "openai/gpt-oss-120b"
JOIN_OPTIONS = {
    "Right outer join": "right",
    "Inner join": "inner",
    "Left outer join": "left",
    "Left anti join": "left_anti",
    "Right anti join": "right_anti",
}


st.set_page_config(
    page_title="Book1 workbook chat",
    page_icon=":material/table_view:",
    layout="wide",
)
st.title("Book1 workbook assistant")
st.caption("Upload a workbook and download a new joined workbook.")

api_key = get_secret("GROQ_API_KEY")
uploaded_workbook = st.file_uploader(
    "Upload Book1.xlsx",
    type=["xlsx"],
)
if uploaded_workbook is None:
    st.info("Upload an Excel workbook with the required sheets to continue.")
    st.stop()

OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
source_file = OUTPUT_DIRECTORY / (
    "uploaded_" + Path(uploaded_workbook.name).name
)
source_file.write_bytes(uploaded_workbook.getvalue())
st.success("Source accepted: {}".format(uploaded_workbook.name))

try:
    selected_join_label = st.selectbox(
        "Join result",
        options=list(JOIN_OPTIONS),
        index=0,
    )
    selected_join = JOIN_OPTIONS[selected_join_label]
    _, joined = prepare_joined_output(selected_join, source_file=source_file)
    result_tables = join_result_tables(load_workbook(source_file))
except (FileNotFoundError, ValueError, ImportError) as error:
    st.error(str(error))
    st.stop()

summary_left, summary_right = st.columns(2)
summary_left.metric(f"{selected_join_label} rows", len(joined))
summary_right.metric("Output tabs", "4 join + Original sheets")

with st.expander("Preview Common_Data"):
    st.dataframe(joined.head(100), width="stretch", key="common_data_preview")

left_tab, right_tab, left_anti_tab, right_anti_tab = st.tabs(
    ["Left Join", "Right Join", "Left Anti Join", "Right Anti Join"]
)
with left_tab:
    st.dataframe(result_tables["Left_Join"].head(100), width="stretch")
with right_tab:
    st.dataframe(result_tables["Right_Join"].head(100), width="stretch")
with left_anti_tab:
    st.dataframe(result_tables["Left_Anti"].head(100), width="stretch")
with right_anti_tab:
    st.dataframe(result_tables["Right_Anti"].head(100), width="stretch")

with open(OUTPUT_WORKBOOK, "rb") as workbook:
    st.download_button(
        "Download joined workbook",
        workbook,
        file_name="common_join_output.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        icon=":material/download:",
    )

if "excel_chat_history" not in st.session_state:
    st.session_state["excel_chat_history"] = []

for message in st.session_state["excel_chat_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input(
    "Ask about the common joined data",
)

if question:
    if not api_key:
        st.error("Set GROQ_API_KEY in the environment or in a .env file.")
        st.stop()
    st.session_state["excel_chat_history"].append(
        {"role": "user", "content": question}
    )
    with st.chat_message("user"):
        st.markdown(question)
    try:
        with st.spinner("Analyzing common data..."):
            result = run_excel_chat(
                question,
                api_key,
                DEFAULT_MODEL,
                join_type=selected_join,
                source_file=source_file,
            )
        answer = result["answer"]
    except (GroqError, RuntimeError, ValueError, FileNotFoundError, OSError) as error:
        answer = "Could not complete the workbook analysis: {}".format(error)
    st.session_state["excel_chat_history"].append(
        {"role": "assistant", "content": answer}
    )
    st.rerun()
