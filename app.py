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

MODEL_NODE1 = "qwen/qwen3.8-27b"
MODEL_NODE2 = "openai/gpt-oss-20b"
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
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ==============================================================================
# 1. PYDANTIC SCHEMAS
# ==============================================================================

class PinDefinition(BaseModel):
    pin_number: str = Field(description="Pin number or ball grid designator")
    pin_name: str = Field(description="Official pin symbol (e.g., VCC, GND, SDA, SCL)")
    pin_type: str = Field(description="Power, Ground, Digital I/O, Analog, or Comm")
    description: str = Field(description="Concise pin function")


class RegisterDefinition(BaseModel):
    register_name: str = Field(description="Register name (e.g., WHO_AM_I, CTRL_REG1)")
    hex_address: str = Field(description="Hex address (e.g., 0x75) or N/A")
    access: str = Field(description="R, W, R/W, or N/A")
    reset_value: str = Field(description="Default reset hex/binary value or N/A")
    bit_fields: str = Field(description="Key bit masks and descriptions")


class ExtractionResult(BaseModel):
    component_name: str
    supply_voltage_min: str = Field(description="Minimum VDD in Volts (e.g., 1.8V)")
    supply_voltage_max: str = Field(description="Maximum VDD in Volts (e.g., 3.6V)")
    logic_high_min: str = Field(description="Minimum V_IH threshold or N/A")
    supported_interfaces: List[str] = Field(description="e.g., ['I2C', 'SPI']")
    default_i2c_address: str = Field(description="7-bit hex address if applicable, else N/A")
    pins: List[PinDefinition]
    registers: List[RegisterDefinition]


class WiringConnection(BaseModel):
    component_pin: str
    mcu_pin: str
    notes: str


class ValidationReport(BaseModel):
    is_compatible: bool
    compatibility_summary: str
    warnings: List[str]
    required_external_components: List[str]
    wiring_table: List[WiringConnection]


class GeneratedDriver(BaseModel):
    language: str
    header_or_module_filename: str
    driver_code: str
    example_main_code: str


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


def extract_relevant_datasheet_text(pdf_bytes: bytes, max_chars: int = 14000) -> str:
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
        if score == 0 and total_chars > 3000:
            continue
        if total_chars + len(text) > max_chars:
            remaining = max_chars - total_chars
            if remaining > 400:
                selected.append((page_num, text[:remaining]))
            break
        selected.append((page_num, text))
        total_chars += len(text)

    selected.sort(key=lambda x: x[0])
    return "\n\n".join([f"--- PAGE {p + 1} ---\n{t}" for p, t in selected])


# ==============================================================================
# 4. GROQ JSON HELPER & WORKFLOW NODES
# ==============================================================================

def call_groq_structured(
    client: Groq,
    model: str,
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[BaseModel],
    max_tokens: int = 950,
) -> Any:
    schema_json = json.dumps(schema_cls.model_json_schema())
    full_system = (
        f"{system_prompt}\n"
        f"Keep your response concise. Respond ONLY with valid JSON matching this schema:\n"
        f"{schema_json}"
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": full_system},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object"},
        temperature=0.05,
        max_tokens=max_tokens,
    )
    raw_content = response.choices[0].message.content
    return schema_cls.model_validate_json(raw_content)


def run_node1_extract(client: Groq, datasheet_text: str) -> ExtractionResult:
    sys_prompt = (
        "You are an expert Embedded Hardware Engineer. Extract key pin configurations, "
        "supply voltage limits, logic thresholds, supported serial interfaces, and the most important "
        "control/data/ID registers from the datasheet text. Keep descriptions ultra-concise "
        "(max 8 words each) and include at most 12 key pins and 10 key registers so JSON stays compact. "
        "Never hallucinate hex addresses—use 'N/A' if absent."
    )
    user_prompt = f"Extract component hardware specifications from this datasheet:\n\n{datasheet_text}"
    return call_groq_structured(client, MODEL_NODE1, sys_prompt, user_prompt, ExtractionResult, max_tokens=950)


def run_node2_validate(client: Groq, extraction: ExtractionResult, mcu_profile: Dict[str, str]) -> ValidationReport:
    sys_prompt = (
        "You are an Electrical Safety & PCB Design Auditor. Compare the component's extracted "
        "voltage/logic ratings against the user's target microcontroller. Flag over-voltage risks, "
        "V_IH logic-high mismatches, missing I2C pull-up resistors, or required decoupling capacitors, "
        "and produce a concise pin-to-pin wiring table."
    )
    user_prompt = (
        f"Component Specs:\n{extraction.model_dump_json()}\n\n"
        f"Target Microcontroller Profile:\n{json.dumps(mcu_profile)}"
    )
    return call_groq_structured(client, MODEL_NODE2, sys_prompt, user_prompt, ValidationReport, max_tokens=1500)


def run_node3_codegen(
    client: Groq,
    extraction: ExtractionResult,
    validation: ValidationReport,
    firmware_target: str,
    bus_choice: str,
) -> GeneratedDriver:
    sys_prompt = (
        "You are a Senior Embedded Firmware Engineer. Write clean, production-grade, well-commented "
        "driver code using the exact register hex addresses and bit masks provided. Include register "
        "constants, an initialization routine (checking WHO_AM_I / Device ID if available), read/write "
        "register helpers, and a runnable main application snippet."
    )
    user_prompt = (
        f"Target Framework: {firmware_target}\n"
        f"Selected Bus: {bus_choice}\n\n"
        f"Component Extraction Data:\n{extraction.model_dump_json()}\n\n"
        f"Hardware Validation Notes:\n{validation.model_dump_json()}"
    )
    return call_groq_structured(client, MODEL_NODE3, sys_prompt, user_prompt, GeneratedDriver, max_tokens=2000)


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
    st.markdown(
        f"""
        <div class="pipeline-grid">
            <div class="step-pill {'done' if n1_cached else ''}">
                <div class="step-label">Node 1 • {MODEL_NODE1}</div>
                <div class="step-title">📌 Pinout & Register Extract</div>
                <span class="step-badge {'cached' if n1_cached else ''}">
                    {'⚡ Cached' if n1_cached else 'Ready'}
                </span>
            </div>
            <div class="step-pill {'done' if n2_cached else ''}">
                <div class="step-label">Node 2 • {MODEL_NODE2}</div>
                <div class="step-title">⚡ Electrical Safety Audit</div>
                <span class="step-badge {'cached' if n2_cached else ''}">
                    {'⚡ Cached' if n2_cached else 'Ready'}
                </span>
            </div>
            <div class="step-pill {'done' if n3_cached else ''}">
                <div class="step-label">Node 3 • {MODEL_NODE3}</div>
                <div class="step-title">💻 Firmware Driver Code</div>
                <span class="step-badge {'cached' if n3_cached else ''}">
                    {'⚡ Cached' if n3_cached else 'Ready'}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Datasheet2Driver: AI Pinout & Embedded Firmware Generator",
        page_icon="🔌",
        layout="wide",
    )
    inject_custom_css()
    init_cache()

    api_key = get_secret_api_key()

    st.markdown(
        """
        <div class="hero-card">
            <h1 class="hero-title">🔌 Datasheet2Driver Studio</h1>
            <p class="hero-subtitle">
                Drop a component PDF datasheet to run a zero-repetition
                <b>Extract → Validate → Code</b> workflow across three dedicated free-tier Groq models.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## ⚙️ Hardware Config")
        st.caption("🔐 API key is loaded securely from `.env` / secrets.")

        st.divider()
        st.subheader("1. Target Hardware")
        st.caption("Changing this re-runs Nodes 2 & 3 only.")
        selected_mcu_label = st.selectbox("Target Microcontroller", list(MCU_PROFILES.keys()))
        mcu_profile = MCU_PROFILES[selected_mcu_label]

        st.subheader("2. Firmware Target")
        st.caption("Changing this re-runs Node 3 only.")
        firmware_target = st.selectbox(
            "Language / Framework",
            ["C++ (Arduino / PlatformIO)", "C (STM32 HAL)", "MicroPython"],
        )
        bus_choice = st.radio("Communication Bus", ["I2C", "SPI", "UART / GPIO"], horizontal=True)

        st.divider()
        if st.button("🗑️ Clear Entire Workflow Cache", use_container_width=True):
            st.session_state.workflow_cache = {}
            st.rerun()

    if not api_key:
        st.error("🔐 Missing `GROQ_API_KEY`. Add it to `.env` or Streamlit secrets and restart.")
        return

    uploaded_pdf = st.file_uploader("📄 Upload Component PDF Datasheet (Sensor, ADC, Transceiver, IC)", type=["pdf"])

    if not uploaded_pdf:
        render_pipeline_cards(False, False, False)
        st.info("👆 Upload a component PDF datasheet above to kick off the 3-stage pipeline.")
        return

    client = Groq(api_key=api_key)
    pdf_bytes = uploaded_pdf.getvalue()
    file_hash = compute_hash(pdf_bytes)

    node1_key = f"node1_{file_hash}"
    node2_key = f"node2_{file_hash}_{compute_hash(mcu_profile)}"
    node3_key = f"node3_{file_hash}_{compute_hash(mcu_profile, firmware_target, bus_choice)}"

    col_r1, col_r2, col_r3 = st.columns(3)
    with col_r1:
        if st.button("🔄 Re-run Node 1 (Extract)", use_container_width=True):
            clear_node_cache(f"node1_{file_hash}")
            clear_node_cache(f"node2_{file_hash}")
            clear_node_cache(f"node3_{file_hash}")
            st.rerun()
    with col_r2:
        if st.button("🔄 Re-run Node 2 (Validate)", use_container_width=True):
            clear_node_cache(f"node2_{file_hash}")
            clear_node_cache(f"node3_{file_hash}")
            st.rerun()
    with col_r3:
        if st.button("🔄 Re-run Node 3 (Codegen)", use_container_width=True):
            clear_node_cache(node3_key)
            st.rerun()

    try:
        extraction: ExtractionResult | None = get_cached(node1_key)
        with st.status(
            f"Node 1 ({MODEL_NODE1}): Pinout & Register Extraction {'⚡ Cached' if extraction else '⏳ Running...'}",
            state="complete" if extraction else "running",
        ) as status1:
            if extraction is None:
                st.write("Scanning high-value datasheet pages (≤14,000 chars)...")
                relevant_text = extract_relevant_datasheet_text(pdf_bytes)
                extraction = run_node1_extract(client, relevant_text)
                set_cached(node1_key, extraction)
                status1.update(label=f"Node 1 ({MODEL_NODE1}): Extraction Complete ✅", state="complete")
            else:
                st.write("Loaded extracted pinout & register JSON from cache.")

        validation: ValidationReport | None = get_cached(node2_key)
        with st.status(
            f"Node 2 ({MODEL_NODE2}): Voltage & Logic Safety Audit {'⚡ Cached' if validation else '⏳ Running...'}",
            state="complete" if validation else "running",
        ) as status2:
            if validation is None:
                st.write(f"Auditing compatibility against **{mcu_profile['mcu']} ({mcu_profile['logic_level']})**...")
                validation = run_node2_validate(client, extraction, mcu_profile)
                set_cached(node2_key, validation)
                status2.update(label=f"Node 2 ({MODEL_NODE2}): Safety Audit Complete ✅", state="complete")
            else:
                st.write("Loaded electrical audit & wiring table from cache.")

        driver: GeneratedDriver | None = get_cached(node3_key)
        with st.status(
            f"Node 3 ({MODEL_NODE3}): Firmware Driver Generation {'⚡ Cached' if driver else '⏳ Running...'}",
            state="complete" if driver else "running",
        ) as status3:
            if driver is None:
                st.write(f"Generating **{firmware_target}** driver for **{bus_choice}**...")
                driver = run_node3_codegen(client, extraction, validation, firmware_target, bus_choice)
                set_cached(node3_key, driver)
                status3.update(label=f"Node 3 ({MODEL_NODE3}): Firmware Generated ✅", state="complete")
            else:
                st.write("Loaded generated firmware code from cache.")

    except Exception as exc:
        st.error(f"Workflow execution failed: {exc}")
        return

    render_pipeline_cards(True, True, True)

    st.divider()
    st.subheader(f"🔬 Component Detected: `{extraction.component_name}`")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Supply Min (VDD)", extraction.supply_voltage_min)
    m2.metric("Supply Max (VDD)", extraction.supply_voltage_max)
    m3.metric("Logic High Min (V_IH)", extraction.logic_high_min)
    m4.metric("Default I2C Addr", extraction.default_i2c_address)

    tab1, tab2, tab3 = st.tabs([
        "📌 1. Pinout & Register Map",
        "⚡ 2. Hardware & Wiring Audit",
        "💻 3. Generated Driver Code",
    ])

    with tab1:
        st.markdown("### Pin Configuration")
        if extraction.pins:
            st.dataframe(pd.DataFrame([p.model_dump() for p in extraction.pins]), use_container_width=True, hide_index=True)
        else:
            st.info("No explicit pin table extracted from the scanned pages.")

        st.markdown("### Register Map")
        if extraction.registers:
            st.dataframe(pd.DataFrame([r.model_dump() for r in extraction.registers]), use_container_width=True, hide_index=True)
        else:
            st.info("No register map extracted (component may be analog or non-register based).")

        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", extraction.component_name)
        st.download_button(
            "⬇️ Download Extracted Hardware Spec (JSON)",
            data=extraction.model_dump_json(indent=2),
            file_name=f"{safe_name}_spec.json",
            mime="application/json",
        )

    with tab2:
        if validation.is_compatible:
            st.success(f"✅ **Compatible with {mcu_profile['mcu']}**: {validation.compatibility_summary}")
        else:
            st.error(f"🚨 **Voltage / Logic Mismatch Detected**: {validation.compatibility_summary}")

        if validation.warnings:
            st.markdown("### ⚠️ Engineering Warnings")
            for w in validation.warnings:
                st.warning(w)

        if validation.required_external_components:
            st.markdown("### 🛠️ Required External Components")
            for comp in validation.required_external_components:
                st.markdown(f"- {comp}")

        st.markdown("### 🔌 Recommended Pin-to-Pin Wiring")
        if validation.wiring_table:
            st.dataframe(
                pd.DataFrame([w.model_dump() for w in validation.wiring_table]),
                use_container_width=True,
                hide_index=True,
            )

    with tab3:
        code_lang = "python" if "MicroPython" in firmware_target else "cpp"
        st.markdown(f"### Driver Module: `{driver.header_or_module_filename}`")
        st.code(driver.driver_code, language=code_lang)

        st.download_button(
            f"⬇️ Download {driver.header_or_module_filename}",
            data=driver.driver_code,
            file_name=driver.header_or_module_filename,
            mime="text/plain",
        )

        st.markdown("### Minimal Application Example")
        st.code(driver.example_main_code, language=code_lang)


if __name__ == "__main__":
    main()
