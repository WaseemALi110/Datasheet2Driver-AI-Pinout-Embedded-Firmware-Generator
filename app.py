import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field

load_dotenv()

MODEL_NODE1 = "openai/gpt-oss-20b"
MODEL_NODE2 = "qwen/qwen3.8-27b"
MODEL_NODE3 = "openai/gpt-oss-120b"


def get_secret_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "").strip()
        except Exception:
            key = ""
    return key


def inject_custom_css() -> None:
    css_path = Path(__file__).parent / "style.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown("<style>" + css + "</style>", unsafe_allow_html=True)


# ==============================================================================
# 1. PYDANTIC SCHEMAS
# ==============================================================================

class PinDefinition(BaseModel):
    pin_number: str = Field(default="N/A")
    pin_name: str = Field(default="N/A")
    pin_type: str = Field(default="N/A")
    description: str = Field(default="N/A")


class RegisterDefinition(BaseModel):
    register_name: str = Field(default="N/A")
    hex_address: str = Field(default="N/A")
    access: str = Field(default="N/A")
    reset_value: str = Field(default="N/A")
    bit_fields: str = Field(default="N/A")


class ExtractionResult(BaseModel):
    component_name: str = Field(default="Unknown Component")
    supply_voltage_min: str = Field(default="N/A")
    supply_voltage_max: str = Field(default="N/A")
    logic_high_min: str = Field(default="N/A")
    supported_interfaces: List[str] = Field(default_factory=list)
    default_i2c_address: str = Field(default="N/A")
    pins: List[PinDefinition] = Field(default_factory=list)
    registers: List[RegisterDefinition] = Field(default_factory=list)


class WiringConnection(BaseModel):
    component_pin: str = Field(default="N/A")
    mcu_pin: str = Field(default="N/A")
    notes: str = Field(default="")


class ValidationReport(BaseModel):
    is_compatible: bool = Field(default=True)
    compatibility_summary: str = Field(default="")
    warnings: List[str] = Field(default_factory=list)
    required_external_components: List[str] = Field(default_factory=list)
    wiring_table: List[WiringConnection] = Field(default_factory=list)


class GeneratedDriver(BaseModel):
    language: str = Field(default="cpp")
    header_or_module_filename: str = Field(default="driver.h")
    driver_code: str = Field(default="")
    example_main_code: str = Field(default="")


# ==============================================================================
# 2. HASHING & CACHE LAYER
# ==============================================================================

def compute_hash(*items: Any) -> str:
    hasher = hashlib.sha256()
    for item in items:
        if isinstance(item, bytes):
            hasher.update(item)
        else:
            payload = json.dumps(item, sort_keys=True, default=str).encode("utf-8")
            hasher.update(payload)
    return hasher.hexdigest()


def init_cache() -> None:
    if "workflow_cache" not in st.session_state:
        st.session_state.workflow_cache = {}


def get_cached(cache_key: str) -> Any:
    return st.session_state.workflow_cache.get(cache_key)


def set_cached(cache_key: str, value: Any) -> None:
    st.session_state.workflow_cache[cache_key] = value


def clear_node_cache(prefix: str) -> None:
    keys = [k for k in st.session_state.workflow_cache if k.startswith(prefix)]
    for k in keys:
        del st.session_state.workflow_cache[k]


# ==============================================================================
# 3. SMART PDF EXTRACTOR
# ==============================================================================

KEYWORDS = [
    "pin configuration", "pin description", "pinout", "terminal",
    "absolute maximum ratings", "electrical characteristics", "operating conditions",
    "register map", "register description", "i2c", "spi", "slave address", "who_am_i",
]


def extract_relevant_datasheet_text(pdf_bytes: bytes, max_chars: int = 12000) -> str:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    scored_pages = []

    for page_num in range(len(doc)):
        text = doc[page_num].get_text("text")
        lower_text = text.lower()
        score = sum(lower_text.count(kw) for kw in KEYWORDS)
        if page_num < 5:
            score += 3
        scored_pages.append((score, page_num, text))

    scored_pages.sort(key=lambda x: x[0], reverse=True)
    selected = []
    total_chars = 0

    for score, page_num, text in scored_pages:
        if score == 0 and total_chars > 2500:
            continue
        if total_chars + len(text) > max_chars:
            remaining = max_chars - total_chars
            if remaining > 400:
                selected.append((page_num, text[:remaining]))
            break
        selected.append((page_num, text))
        total_chars += len(text)

    selected.sort(key=lambda x: x[0])
    chunks = ["--- PAGE " + str(p + 1) + " ---\n" + t for p, t in selected]
    return "\n\n".join(chunks)


# ==============================================================================
# 4. BULLETPROOF JSON EXTRACTOR & GROQ CALLER
# ==============================================================================

def extract_json_object(raw_text: str) -> str:
    text = (raw_text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def call_groq_structured(
    client: Groq,
    model: str,
    system_
