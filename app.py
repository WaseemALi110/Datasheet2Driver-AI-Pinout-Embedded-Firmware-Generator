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
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[BaseModel],
    max_tokens: int = 1200,
) -> Any:
    schema_json = json.dumps(schema_cls.model_json_schema())
    full_system = (
        f"{system_prompt}\n"
        f"IMPORTANT: Output ONLY a single raw JSON object (no markdown, no explanation, no <think> tags) "
        f"matching this schema:\n{schema_json}"
    )

    last_error = None
    for attempt in range(2):
        prompt = user_prompt if attempt == 0 else (
            f"{user_prompt}\n\nKeep the JSON MUCH shorter and more concise so it finishes completely."
        )
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": full_system},
                {"role": "user", "content": prompt},
            ],
            temperature=0.05,
            max_tokens=max_tokens,
        )
        raw_content = response.choices[0].message.content or ""
        try:
            json_str = extract_json_object(raw_content)
            return schema_cls.model_validate_json(json_str)
        except Exception as exc:
            last_error = exc

    raise ValueError(f"Could not parse valid JSON from {model} after 2 attempts: {last_error}")


def run_node1_extract(client: Groq, datasheet_text: str) -> ExtractionResult:
    sys_prompt = (
        "You are an Embedded Hardware Engineer. Extract key specs from the datasheet. "
        "Keep every description under 6 words. Include AT MOST 8 key pins and AT MOST 8 key registers. "
        "Use 'N/A' for missing values. Never hallucinate hex addresses."
    )
    user_prompt = f"Extract specs from this datasheet:\n\n{datasheet_text}"
    return call_groq_structured(client, MODEL_NODE1, sys_prompt, user_prompt, ExtractionResult, max_tokens=1800)


def run_node2_validate(client: Groq, extraction: ExtractionResult, mcu_profile: Dict[str, str]) -> ValidationReport:
    sys_prompt = (
        "You are an Electrical Safety Auditor. Compare component voltage/logic specs with the target MCU. "
        "Keep compatibility_summary under 20 words, warnings max 3 short bullets, required_external_components "
        "max 4 short items, and wiring_table max 6 rows."
    )
    user_prompt = (
        f"Component Specs:\n{extraction.model_dump_json()}\n\n"
        f"Target MCU:\n{json.dumps(mcu_profile)}"
    )
    return call_groq_structured(client, MODEL_NODE2, sys_prompt, user_prompt, ValidationReport, max_tokens=900)


def run_node3_codegen(
    client: Groq,
    extraction: ExtractionResult,
    validation: ValidationReport,
    firmware_target: str,
    bus_choice: str,
) -> GeneratedDriver:
    sys_prompt = (
        "You are a Senior Embedded Firmware Engineer. Generate clean, concise, ready-to-flash driver code "
        "using the extracted register hex addresses. Include register defines, init(), read/write helpers, "
        "and a minimal main example. Keep comments brief so JSON completes cleanly."
    )
    user_prompt = (
        f"Target Framework: {firmware_target}\n"
        f"Bus: {bus_choice}\n\n"
        f"Component Data:\n{extraction.model_dump_json()}\n\n"
        f"Validation:\n{validation.model_dump_json()}"
    )
    return call_groq_structured(client, MODEL_NODE3, sys_prompt, user_prompt, GeneratedDriver, max_tokens=2200)


# ==============================================================================
# 5. STREAMLIT UI
# ==============================================================================

MCU_PROFILES = {
    "ESP32 (3.3V Logic, Non-5V Tolerant)": {"mcu": "ESP32", "vdd": "3.3V", "logic_level": "3.3V", "5v_tolerant": "No"},
    "STM32F4 (3.3V Logic, 5V-Tolerant I/O)": {"mcu": "STM32F4", "vdd": "3.3V", "logic_level": "3.3V", "5v_tolerant": "Yes (FT pins)"},
    "Arduino Uno / ATmega328P (5.0V Logic)": {"mcu": "Arduino Uno", "vdd": "5.0V", "logic_level": "5.0V", "5v_tolerant": "Yes"},
    "Raspberry Pi Pico / RP2040 (3.3V Logic)": {"mcu": "RP2040", "vdd": "3.3V", "logic_level": "3.3V", "5v_tolerant": "No"},
}


def render_pipeline_cards(n1_cached: bool, n2_cached: bool, n3_cached: bool) -> None:
    def card_html(label: str, title: str, cached: bool) -> str:
        done_cls = "done" if cached else ""
        badge_cls = "cached" if cached else ""
        badge_txt = "⚡ Cached" if cached else "Ready"
        return (
            '<div class="step-pill ' + done_cls + '">'
            '<div class="step-label">' + label + '</div>'
            '<div class="step-title">' + title + '</div>'
            '<span class="step-badge ' + badge_cls + '">' + badge_txt + '</span>'
            '</div>'
        )

    html = (
        '<div class="pipeline-grid">'
        + card_html("Node 1 • " + MODEL_NODE1, "📌 Pinout & Register Extract", n1_cached)
        + card_html("Node 2 • " + MODEL_NODE2, "⚡ Electrical Safety Audit", n2_cached)
        + card_html("Node 3 • " + MODEL_NODE3, "💻 Firmware Driver Code", n3_cached)
        + '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="Datasheet2Driver: AI Pinout & Embedded Firmware Generator",
        page_icon="🔌",
        layout="wide",
    )
    inject_custom_css()
    init_cache()

    api_key = get_secret_api_key()

    hero_html = (
        '<div class="hero-card">'
        '<h1 class="hero-title">🔌 Datasheet2Driver Studio</h1>'
        '<p class="hero-subtitle">'
        'Drop a component PDF datasheet to run a zero-repetition '
        '<b>Extract → Validate → Code</b> workflow across three dedicated free-tier Groq models.'
        '</p>'
        '</div>'
    )
    st.markdown(hero_html, unsafe_allow_
