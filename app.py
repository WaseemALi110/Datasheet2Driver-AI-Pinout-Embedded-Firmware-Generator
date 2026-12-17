import hashlib
import json
import os
import re
from typing import Any, Dict, List

import fitz  # PyMuPDF
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field

load_dotenv()

# Each model has its own separate 8,000 TPM free-tier bucket on Groq,
# so spreading the 3 workflow nodes across models prevents back-to-back rate limits.
MODEL_NODE1 = "qwen/qwen3.8-27b"       # Fast & accurate structured extraction (8K TPM / 1K OTPM)
MODEL_NODE2 = "openai/gpt-oss-20b"     # Fast electrical/logic audit (8K TPM)
MODEL_NODE3 = "openai/gpt-oss-120b"    # Best code generation quality (8K TPM)


def get_secret_api_key() -> str:
    """Silently loads GROQ_API_KEY from environment/.env or Streamlit secrets."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "").strip()
        except Exception:
            key = ""
    return key


# ==============================================================================
# 1. VIBRANT RESPONSIVE UI THEME (CSS)
# ==============================================================================

def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* Global responsive canvas */
        .stApp {
            background: radial-gradient(circle at 12% 10%, rgba(14, 165, 233, 0.14), transparent 36%),
                        radial-gradient(circle at 88% 15%, rgba(139, 92, 246, 0.16), transparent 38%),
                        linear-gradient(160deg, #070b14 0%, #0d1424 55%, #09111f 100%);
            color: #e2e8f0;
        }

        /* Hero banner */
        .hero-card {
            background: linear-gradient(135deg, rgba(14, 165, 233, 0.18), rgba(139, 92, 246, 0.18));
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 18px;
            padding: 1.5rem 1.8rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
            backdrop-filter: blur(10px);
        }
        .hero-title {
            font-size: clamp(1.5rem, 3vw, 2.35rem);
            font-weight: 800;
            margin: 0;
            background: linear-gradient(90deg, #38bdf8, #a78bfa, #34d399);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-subtitle {
            color: #cbd5e1;
            margin-top: 0.45rem;
            font-size: 0.98rem;
        }

        /* Pipeline stepper pills */
        .pipeline-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
            gap: 0.85rem;
            margin: 0.9rem 0 1.35rem 0;
        }
        .step-pill {
            border-radius: 14px;
            padding: 0.9rem 1.1rem;
            border: 1px solid rgba(148, 163, 184, 0.2);
            background: rgba(15, 23, 42, 0.72);
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .step-pill:hover {
            transform: translateY(-2px);
            border-color: rgba(56, 189, 248, 0.6);
            box-shadow: 0 8px 20px rgba(14, 165, 233, 0.18);
        }
        .step-pill.done {
            border-color: rgba(52, 211, 153, 0.55);
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(15, 23, 42, 0.8));
        }
        .step-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94a3b8;
            font-weight: 700;
        }
        .step-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0.18rem 0;
        }
        .step-badge {
            display: inline-block;
            font-size: 0.73rem;
            font-weight: 700;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            background: rgba(56, 189, 248, 0.2);
            color: #7dd3fc;
        }
        .step-badge.cached {
            background: rgba(52, 211, 153, 0.22);
            color: #6ee7b7;
        }

        /* Metric cards */
        div[data-testid="stMetric"] {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(139, 92, 246, 0.35);
            border-radius: 14px;
            padding: 0.85rem 1rem;
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
        }
        div[data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: #38bdf8 !important;
            font-weight: 800;
        }

        /* Vibrant buttons */
        div.stButton > button, div.stDownloadButton > button {
            background: linear-gradient(90deg, #0284c7, #7c3aed);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        div.stButton > button:hover, div.stDownloadButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(124, 58, 237, 0.4);
            color: #ffffff;
        }

        /* Tabs styling */
        button[data-baseweb="tab"] {
            border-radius: 10px 10px 0 0;
            font-weight: 700;
            color: #cbd5e1;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #38bdf8 !important;
            border-bottom-color: #38bdf8 !important;
        }

        /* Sidebar polish */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090f1d 0%, #111827 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.2);
        }

        /* Mobile tweaks */
        @media (max-width: 768px) {
            .hero-card { padding: 1.1rem 1.2rem; }
            .pipeline-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# 2. PYDANTIC SCHEMAS (Strict Data Contracts Between Workflow Nodes)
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
# 3. DETERMINISTIC HASHING & CACHE LAYER (Prevents Step Repetition)
# ==============================================================================

def compute_hash(*items: Any) -> str:
    """Creates a deterministic SHA-256 fingerprint for files or config dicts."""
    hasher = hashlib.sha256()
    for item in items:
        if isinstance(item, bytes):
            hasher.update(item)
        else:
            hasher.update(json.dumps(item, sort_keys=True, default=str).encode
