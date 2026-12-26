"""Resolve application secrets locally and on Streamlit Cloud."""

from __future__ import annotations

import os

from dotenv import load_dotenv


load_dotenv()


def get_secret(name: str) -> str:
    value = os.getenv(name)
    if value:
        return value

    try:
        import streamlit as st
        from streamlit.errors import StreamlitSecretNotFoundError
    except ImportError:
        return ""

    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except (AttributeError, KeyError, RuntimeError, StreamlitSecretNotFoundError):
        pass

    return ""
