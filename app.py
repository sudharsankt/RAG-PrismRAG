"""
PrismRAG Studio — High-Speed Multithreaded RAG Workspace (Streamlit).

Run:
    streamlit run app.py
"""

from __future__ import annotations

import html
import os
import time

import numpy as np
import streamlit as st

from rag_engine import (
    PROVIDERS,
    SUPPORTED_EXTENSIONS,
    HybridIndex,
    detect_provider_from_key,
    embed_texts_gemini_parallel,
    explain_error,
    highlight_passage_html,
    ingest_files_parallel,
    is_broad_summary_query,
    rewrite_followup_query,
    sample_representative_hits,
    stream_rag_answer,
    test_provider_connection,
)


# --------------------------------------------------------------------------
# High-Contrast Design System & Animations
# --------------------------------------------------------------------------

APP_TITLE = "PrismRAG Studio"
BRAND_NAME = "PrismRAG"
BRAND_LOGO_SVG = (
    '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
    'aria-hidden="true">'
    '<polygon points="12 2 21 8.5 21 15.5 12 22 3 15.5 3 8.5 12 2"/>'
    '<polyline points="12 22 12 12 21 8.5"/>'
    '<line x1="12" y1="12" x2="3" y2="8.5"/>'
    '<circle cx="12" cy="12" r="2" fill="currentColor" stroke="none"/>'
    '</svg>'
)

THEMES = {
    "Emerald Nocturne": {
        "bg": "#060D0B",
        "bg2": "#0A1512",
        "surface": "#0E1C18",
        "elevated": "#142721",
        "side": "#08120F",
        "ink": "#F8FAFC",
        "ink2": "#E2E8F0",
        "muted": "#9EC0B4",
        "line": "#1F3B32",
        "accent": "#10B981",
        "accent2": "#F59E0B",
        "soft": "#103026",
        "onaccent": "#03140E",
        "good": "#34D399",
        "good_bg": "#0A2E22",
        "warn": "#FBBF24",
        "warn_bg": "#2B2008",
        "bad": "#FB7185",
        "bad_bg": "#2E1218",
        "mark_bg": "#065F46",
        "mark_ink": "#ECFDF5",
        "code_bg": "#07120F",
        "shadow": "0 10px 30px rgba(0, 0, 0, 0.45)",
    },
    "Crimson Onyx": {
        "bg": "#0B080D",
        "bg2": "#120D16",
        "surface": "#17101C",
        "elevated": "#211728",
        "side": "#0F0B12",
        "ink": "#FAFAFA",
        "ink2": "#E4E4E7",
        "muted": "#BCAFC4",
        "line": "#362642",
        "accent": "#FB7185",
        "accent2": "#FB923C",
        "soft": "#341624",
        "onaccent": "#1B060D",
        "good": "#4ADE80",
        "good_bg": "#0F2B1A",
        "warn": "#FBBF24",
        "warn_bg": "#2E2009",
        "bad": "#F87171",
        "bad_bg": "#321317",
        "mark_bg": "#881337",
        "mark_ink": "#FFF1F2",
        "code_bg": "#110B15",
        "shadow": "0 10px 30px rgba(0, 0, 0, 0.48)",
    },
    "Solarized Ivory": {
        "bg": "#FAF6EE",
        "bg2": "#F3ECE0",
        "surface": "#FFFFFF",
        "elevated": "#F7F2E8",
        "side": "#F2EBDE",
        "ink": "#1C1917",
        "ink2": "#292524",
        "muted": "#57534E",
        "line": "#DDD3C2",
        "accent": "#0F766E",
        "accent2": "#D97706",
        "soft": "#CCFBF1",
        "onaccent": "#FFFFFF",
        "good": "#047857",
        "good_bg": "#D1FAE5",
        "warn": "#B45309",
        "warn_bg": "#FEF3C7",
        "bad": "#B91C1C",
        "bad_bg": "#FEE2E2",
        "mark_bg": "#FDE68A",
        "mark_ink": "#1C1917",
        "code_bg": "#F4EFE6",
        "shadow": "0 8px 24px rgba(28, 25, 23, 0.08)",
    },
    "Nordic Glacier": {
        "bg": "#F4F6FB",
        "bg2": "#EBF0F8",
        "surface": "#FFFFFF",
        "elevated": "#F8FAFC",
        "side": "#ECEFF7",
        "ink": "#0F172A",
        "ink2": "#1E293B",
        "muted": "#475569",
        "line": "#CBD5E1",
        "accent": "#6D28D9",
        "accent2": "#0284C7",
        "soft": "#EDE9FE",
        "onaccent": "#FFFFFF",
        "good": "#059669",
        "good_bg": "#D1FAE5",
        "warn": "#D97706",
        "warn_bg": "#FEF3C7",
        "bad": "#DC2626",
        "bad_bg": "#FEE2E2",
        "mark_bg": "#DDD6FE",
        "mark_ink": "#1E1B4B",
        "code_bg": "#F1F5F9",
        "shadow": "0 8px 24px rgba(15, 23, 42, 0.08)",
    },
}

STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

@keyframes foFadeUp {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}
@keyframes foPulseDot {
  0%, 100% { transform: scale(1); opacity: 1; }
  50%      { transform: scale(1.35); opacity: 0.65; }
}
@keyframes foShimmer {
  0%   { background-position: 0% 50%; }
  50%  { background-position: 100% 50%; }
  100% { background-position: 0% 50%; }
}
@keyframes foGrowBar {
  from { width: 0%; }
}

html, body, .stApp, button, input, textarea, select {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
  -webkit-font-smoothing: antialiased;
}
code, pre, .fo-mono {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

.stApp {
  background: radial-gradient(1200px 600px at 15% -10%, var(--soft) 0%, transparent 55%),
              var(--bg) !important;
  color: var(--ink) !important;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: transparent !important;
  color: var(--ink) !important;
}
header[data-testid="stHeader"] {
  background: transparent !important;
}
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg {
  color: var(--ink) !important;
  fill: var(--ink) !important;
}
footer, [data-testid="stDecoration"] { display: none !important; }

.block-container {
  max-width: 1120px !important;
  padding-top: 1.6rem !important;
  padding-bottom: 6.5rem !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--side) !important;
  border-right: 1px solid var(--line) !important;
}
[data-testid="stSidebar"] > div:first-child {
  background: var(--side) !important;
}
[data-testid="stSidebar"] .block-container {
  padding-top: 1.25rem !important;
}
[data-testid="stSidebar"] * {
  color: var(--ink);
}

/* Global typography visibility guarantees */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  color: var(--ink) !important;
  letter-spacing: -0.02em;
  font-weight: 700;
}
.stApp p, .stApp li, .stApp label, .stApp span,
.stApp [data-testid="stMarkdownContainer"],
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li,
.stApp [data-testid="stMarkdownContainer"] strong,
.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p {
  color: var(--ink) !important;
}
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
  font-size: 0.84rem !important;
}
[data-testid="stMarkdownContainer"] p {
  line-height: 1.65;
}
[data-testid="stMarkdownContainer"] a {
  color: var(--accent) !important;
  text-decoration: underline;
  text-underline-offset: 2px;
}
[data-testid="stMarkdownContainer"] code {
  background: var(--code_bg) !important;
  color: var(--accent) !important;
  border: 1px solid var(--line);
  padding: 0.12rem 0.38rem;
  border-radius: 5px;
  font-size: 0.86em;
}
[data-testid="stMarkdownContainer"] pre {
  background: var(--code_bg) !important;
  border: 1px solid var(--line) !important;
  border-radius: 10px !important;
  padding: 0.85rem 1rem !important;
}
[data-testid="stMarkdownContainer"] pre code {
  border: none;
  padding: 0;
  color: var(--ink) !important;
}
[data-testid="stMarkdownContainer"] table {
  border-collapse: collapse;
  width: 100%;
  margin: 0.6rem 0;
}
[data-testid="stMarkdownContainer"] th,
[data-testid="stMarkdownContainer"] td {
  border: 1px solid var(--line) !important;
  padding: 0.45rem 0.7rem !important;
  color: var(--ink) !important;
  background: var(--surface) !important;
}
[data-testid="stMarkdownContainer"] th {
  background: var(--elevated) !important;
  font-weight: 600;
}

/* Hero & Header */
.fo-hero-card {
  position: relative;
  overflow: hidden;
  background: linear-gradient(135deg, var(--surface) 0%, var(--elevated) 100%);
  border: 1px solid var(--line);
  border-radius: 18px;
  padding: 1.15rem 1.35rem;
  box-shadow: var(--shadow);
  margin-bottom: 0.95rem;
  animation: foFadeUp 0.36s ease-out both;
}
.fo-accent-line {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 4px;
  background: linear-gradient(90deg, var(--accent), var(--accent2), var(--good), var(--accent));
  background-size: 260% 260%;
  animation: foShimmer 6s ease infinite;
}
.fo-hero {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
}
.fo-hero-left {
  display: flex;
  align-items: center;
  gap: 0.9rem;
}
.fo-logo-tile svg, .fo-brand-mark svg {
  color: var(--onaccent) !important;
  stroke: var(--onaccent) !important;
  display: block;
}
.fo-logo-tile {
  width: 46px;
  height: 46px;
  border-radius: 13px;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  color: var(--onaccent) !important;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  box-shadow: var(--shadow);
}
.fo-title {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 1.85rem;
  font-weight: 800;
  line-height: 1.1;
  margin: 0;
  color: var(--ink);
}
.fo-sub {
  color: var(--muted);
  margin: 0.22rem 0 0 0;
  font-size: 0.92rem;
}
.fo-badge-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.44rem 0.92rem;
  border-radius: 999px;
  border: 1px solid var(--line);
  background: var(--surface);
  color: var(--ink);
  font-size: 0.81rem;
  font-weight: 600;
}
.fo-dot {
  width: 9px;
  height: 9px;
  border-radius: 50%;
  display: inline-block;
  animation: foPulseDot 2s ease-in-out infinite;
}
.fo-dot-good { background: var(--good); box-shadow: 0 0 9px var(--good); }
.fo-dot-warn { background: var(--warn); box-shadow: 0 0 9px var(--warn); }

/* Stats Bar */
.fo-stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.75rem;
  margin-bottom: 1.05rem;
  animation: foFadeUp 0.44s ease-out both;
}
.fo-stat {
  background: var(--surface);
  border: 1px solid var(--line);
  border-top: 3px solid var(--accent);
  border-radius: 14px;
  padding: 0.78rem 0.95rem;
  box-shadow: var(--shadow);
  transition: transform 0.18s ease, border-color 0.18s ease;
}
.fo-stat:nth-child(2) { border-top-color: var(--accent2); }
.fo-stat:nth-child(3) { border-top-color: var(--good); }
.fo-stat:nth-child(4) { border-top-color: var(--warn); }
.fo-stat:hover {
  transform: translateY(-2px);
  border-color: var(--accent);
}
.fo-stat-label {
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--muted);
  font-weight: 700;
  margin-bottom: 0.18rem;
}
.fo-stat-val {
  font-size: 1.15rem;
  font-weight: 700;
  color: var(--ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.fo-stat-sub {
  font-size: 0.75rem;
  color: var(--muted);
  margin-top: 0.14rem;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

/* Sidebar sections */
.fo-brand-wrap {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  margin-bottom: 0.65rem;
}
.fo-brand-mark {
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  color: var(--onaccent) !important;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-weight: 800;
  font-size: 1.05rem;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}
.fo-brand {
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 1.38rem;
  font-weight: 800;
  color: var(--ink) !important;
  line-height: 1.05;
}
.fo-brand-sub {
  color: var(--muted) !important;
  font-size: 0.78rem;
  margin-top: 0.12rem;
}
.fo-swatch-row {
  display: flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.35rem 0.6rem;
  border-radius: 9px;
  background: var(--surface);
  border: 1px solid var(--line);
  margin: -0.25rem 0 0.55rem 0;
  font-size: 0.75rem;
  color: var(--muted) !important;
}
.fo-swatch {
  width: 12px;
  height: 12px;
  border-radius: 50%;
  border: 1px solid var(--line);
  display: inline-block;
}
.fo-side-title {
  font-weight: 700;
  font-size: 0.74rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted) !important;
  margin: 0.95rem 0 0.45rem 0;
  padding-bottom: 0.28rem;
  border-bottom: 1px solid var(--line);
}
.fo-doc {
  background: var(--surface);
  border: 1px solid var(--line);
  border-left: 3px solid var(--accent);
  border-radius: 10px;
  padding: 0.52rem 0.68rem;
  transition: border-color 0.16s ease, transform 0.16s ease;
}
.fo-doc:hover {
  border-color: var(--accent);
  transform: translateX(2px);
}
.fo-doc-head {
  display: flex;
  align-items: center;
  gap: 0.42rem;
}
.fo-ext-pill {
  font-size: 0.66rem;
  font-weight: 700;
  text-transform: uppercase;
  padding: 0.08rem 0.35rem;
  border-radius: 5px;
  background: var(--soft);
  color: var(--accent) !important;
  flex-shrink: 0;
}
.fo-doc b {
  display: block;
  font-size: 0.84rem;
  font-weight: 600;
  color: var(--ink) !important;
  word-break: break-word;
}
.fo-doc span.fo-doc-meta {
  display: block;
  margin-top: 0.14rem;
  font-size: 0.74rem;
  color: var(--muted) !important;
}

/* Empty Onboarding Cards */
.fo-empty {
  border: 1px solid var(--line);
  border-radius: 16px;
  background: var(--surface);
  padding: 1.5rem 1.6rem;
  box-shadow: var(--shadow);
  margin-bottom: 1rem;
  animation: foFadeUp 0.4s ease-out both;
}
.fo-empty h3 {
  margin: 0 0 0.35rem 0;
  font-size: 1.28rem;
  color: var(--ink) !important;
}
.fo-empty-lead {
  color: var(--muted) !important;
  margin: 0 0 1rem 0;
  font-size: 0.94rem;
}
.fo-steps {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.8rem;
}
.fo-step {
  background: var(--elevated);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.9rem 1rem;
  transition: border-color 0.18s ease, transform 0.18s ease;
}
.fo-step:hover {
  border-color: var(--accent);
  transform: translateY(-2px);
}
.fo-step-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border-radius: 7px;
  background: var(--soft);
  color: var(--accent) !important;
  font-weight: 700;
  font-size: 0.8rem;
  margin-bottom: 0.45rem;
}
.fo-step b {
  display: block;
  color: var(--ink) !important;
  font-size: 0.92rem;
  margin-bottom: 0.25rem;
}
.fo-step p {
  margin: 0;
  font-size: 0.83rem;
  color: var(--muted) !important;
  line-height: 1.45;
}

/* Chat Messages */
[data-testid="stChatMessage"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-left: 3px solid var(--accent2) !important;
  border-radius: 15px !important;
  padding: 1rem 1.2rem !important;
  margin-bottom: 0.85rem !important;
  box-shadow: var(--shadow);
  animation: foFadeUp 0.28s ease-out both;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: var(--elevated) !important;
  border-left: 3px solid var(--accent) !important;
}
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] span {
  color: var(--ink) !important;
}
.fo-meta-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem;
  margin-top: 0.55rem;
  margin-bottom: 0.25rem;
}
.fo-chip {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  padding: 0.18rem 0.55rem;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  background: var(--elevated);
  border: 1px solid var(--line);
  color: var(--ink2) !important;
}
.fo-chip-accent {
  background: var(--soft);
  color: var(--accent) !important;
  border-color: transparent;
}

/* Chat Input */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
  background: var(--bg) !important;
  border-top: 1px solid var(--line);
}
[data-testid="stChatInput"] {
  background: var(--surface) !important;
  border: 1.5px solid var(--line) !important;
  border-radius: 14px !important;
  box-shadow: var(--shadow);
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--accent) !important;
}
[data-testid="stChatInput"] textarea {
  color: var(--ink) !important;
  background: transparent !important;
  caret-color: var(--accent) !important;
}
[data-testid="stChatInput"] textarea::placeholder {
  color: var(--muted) !important;
  opacity: 1 !important;
}
[data-testid="stChatInput"] button {
  color: var(--accent) !important;
}

/* Source Cards & Highlights */
.src-card {
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.85rem 1rem;
  background: var(--elevated);
  margin-bottom: 0.65rem;
  animation: foFadeUp 0.25s ease-out both;
  transition: border-color 0.18s ease, transform 0.18s ease;
}
.src-card:hover {
  border-color: var(--accent);
  transform: translateY(-1px);
}
.src-top {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.55rem;
  margin-bottom: 0.45rem;
}
.src-id {
  background: var(--soft);
  color: var(--accent) !important;
  font-weight: 700;
  font-size: 0.78rem;
  min-width: 1.6rem;
  height: 1.6rem;
  padding: 0 0.4rem;
  border-radius: 7px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}
.src-name {
  font-size: 0.9rem;
  font-weight: 600;
  color: var(--ink) !important;
  flex: 1;
  min-width: 0;
  word-break: break-word;
}
.src-score {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--accent) !important;
  white-space: nowrap;
}
.src-bar {
  height: 5px;
  background: var(--line);
  border-radius: 999px;
  overflow: hidden;
  margin-bottom: 0.55rem;
}
.src-bar div {
  height: 100%;
  background: linear-gradient(90deg, var(--accent), var(--accent2));
  border-radius: 999px;
  animation: foGrowBar 0.55s ease-out both;
}
.src-text {
  font-size: 0.88rem;
  line-height: 1.6;
  color: var(--ink2) !important;
}
mark.fo-hl {
  background: var(--mark_bg);
  color: var(--mark_ink);
  padding: 0.05rem 0.25rem;
  border-radius: 4px;
  font-weight: 600;
}

/* Status Banner */
.fo-banner {
  border-radius: 10px;
  padding: 0.65rem 0.9rem;
  font-size: 0.86rem;
  font-weight: 500;
  margin-bottom: 0.75rem;
  border: 1px solid var(--line);
  animation: foFadeUp 0.25s ease-out both;
}
.fo-banner-good { background: var(--good_bg); color: var(--good) !important; border-color: var(--good); }
.fo-banner-warn { background: var(--warn_bg); color: var(--warn) !important; border-color: var(--warn); }
.fo-banner-bad  { background: var(--bad_bg);  color: var(--bad)  !important; border-color: var(--bad); }

/* Streamlit Buttons & Inputs */
.stButton > button, .stDownloadButton > button {
  background: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  transition: transform 0.14s ease, border-color 0.16s ease, color 0.16s ease, box-shadow 0.16s ease !important;
}
.stButton > button p, .stDownloadButton > button p {
  color: inherit !important;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--accent) !important;
  color: var(--accent) !important;
  transform: translateY(-1px);
}
.stButton > button[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
  color: var(--onaccent) !important;
  border-color: transparent !important;
  box-shadow: var(--shadow);
}
.stButton > button[data-testid="stBaseButton-primary"] p,
.stButton > button[kind="primary"] p {
  color: var(--onaccent) !important;
}
.stButton > button[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover {
  filter: brightness(1.08);
  color: var(--onaccent) !important;
}
.stButton > button:disabled {
  opacity: 0.45 !important;
  transform: none !important;
}

/* Baseweb Inputs, Selectboxes, Popovers, MultiSelect */
[data-baseweb="input"] > div,
[data-baseweb="select"] > div,
[data-baseweb="textarea"] > div,
[data-baseweb="base-input"] {
  background: var(--surface) !important;
  border-color: var(--line) !important;
  color: var(--ink) !important;
  border-radius: 10px !important;
}
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea,
[data-baseweb="select"] span,
[data-baseweb="select"] input,
[data-baseweb="select"] div {
  color: var(--ink) !important;
}
[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {
  color: var(--muted) !important;
  opacity: 1 !important;
}
[data-baseweb="select"] svg {
  fill: var(--ink) !important;
  color: var(--ink) !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[data-baseweb="menu"] ul {
  background: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
}
[data-baseweb="menu"] li,
[data-baseweb="menu"] [role="option"] {
  background: var(--surface) !important;
  color: var(--ink) !important;
}
[data-baseweb="menu"] li:hover,
[data-baseweb="menu"] [role="option"]:hover,
[data-baseweb="menu"] [aria-selected="true"] {
  background: var(--soft) !important;
  color: var(--ink) !important;
}
[data-baseweb="tag"] {
  background: var(--soft) !important;
  color: var(--ink) !important;
  border: 1px solid var(--accent) !important;
}
[data-baseweb="tag"] span {
  color: var(--ink) !important;
}

/* File Uploader */
[data-testid="stFileUploaderDropzone"] {
  background: var(--surface) !important;
  border: 1.5px dashed var(--line) !important;
  border-radius: 12px !important;
  transition: border-color 0.18s ease !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--accent) !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] div,
[data-testid="stFileUploaderFileName"],
[data-testid="stFileUploaderFileData"] small {
  color: var(--ink2) !important;
}
[data-testid="stFileUploaderDropzone"] button {
  background: var(--elevated) !important;
  color: var(--ink) !important;
  border: 1px solid var(--line) !important;
}

/* Expander, Status, Alerts, Radio Pills, Sliders */
[data-testid="stExpander"] {
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  background: var(--surface) !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary svg {
  color: var(--ink) !important;
  fill: var(--ink) !important;
  font-weight: 600 !important;
}
[data-testid="stStatusWidget"],
[data-testid="stStatus"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 12px !important;
  color: var(--ink) !important;
}
[data-testid="stAlert"] {
  border-radius: 12px !important;
}
[data-testid="stAlert"] p {
  color: var(--ink) !important;
}
div[data-testid="stSlider"] [role="slider"] {
  background: var(--accent) !important;
}
div[data-testid="stSlider"] [data-testid="stTickBarMin"],
div[data-testid="stSlider"] [data-testid="stTickBarMax"],
div[data-testid="stSlider"] p {
  color: var(--muted) !important;
}
[data-testid="stRadio"] > div[role="radiogroup"] {
  gap: 0.45rem;
}
[data-testid="stRadio"] label {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: 999px !important;
  padding: 0.3rem 0.85rem !important;
  transition: border-color 0.16s ease, background 0.16s ease;
}
[data-testid="stRadio"] label:hover {
  border-color: var(--accent) !important;
}
[data-testid="stRadio"] label[data-checked="true"],
[data-testid="stRadio"] label:has(input:checked) {
  background: var(--soft) !important;
  border-color: var(--accent) !important;
}
[data-testid="stRadio"] label p {
  font-weight: 600 !important;
  font-size: 0.86rem !important;
}

:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }

@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
@media (max-width: 820px) {
  .fo-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .fo-steps { grid-template-columns: 1fr; }
}
"""


def inject_css(theme_name: str) -> None:
    t = THEMES.get(theme_name, THEMES["Emerald Nocturne"])
    variables = ":root{" + "".join(f"--{k}:{v};" for k, v in t.items()) + "}"
    st.markdown(f"<style>{variables}{STATIC_CSS}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# State & Helpers
# --------------------------------------------------------------------------

def _env_key_and_provider() -> tuple[str, str]:
    try:
        for secret_name, prov in (("GROQ_API_KEY", "Groq"), ("GEMINI_API_KEY", "Gemini"), ("GOOGLE_API_KEY", "Gemini")):
            if secret_name in st.secrets and st.secrets[secret_name]:
                return str(st.secrets[secret_name]).strip(), prov
    except Exception:  # noqa: BLE001
        pass
    for env_name, prov in (("GROQ_API_KEY", "Groq"), ("GEMINI_API_KEY", "Gemini"), ("GOOGLE_API_KEY", "Gemini")):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val, prov
    return "", "Groq"


def init_state() -> None:
    env_key, env_prov = _env_key_and_provider()
    defaults = {
        "theme": "Emerald Nocturne",
        "workspace_view": "Ask & Chat",
        "provider": env_prov,
        "api_key_saved": env_key,
        "model_choice": PROVIDERS[env_prov]["models"][0],
        "custom_model": "",
        "retrieval_mode": "Hybrid Local (Instant)",
        "docs": {},             # doc_id -> {"name", "pages", "passages", "chars", "ms"}
        "chunks": [],           # list of {"doc_id", "doc", "page", "text"}
        "dense_emb": None,      # np.ndarray | None
        "index": HybridIndex(),
        "messages": [],         # {"role", "content", "sources", "meta"}
        "uploader_key": 0,
        "last_ingest_events": [],
        "last_ingest_ms": 0.0,
        "last_latency": None,
        "conn_status": None,    # (ok, msg)
        "pending_prompt": None,
        "ingest_toast": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def rebuild_index() -> float:
    idx: HybridIndex = st.session_state.index
    return idx.build(st.session_state.chunks, st.session_state.dense_emb)


def remove_doc(doc_id: str) -> None:
    chunks = st.session_state.chunks
    keep = [i for i, c in enumerate(chunks) if c["doc_id"] != doc_id]
    st.session_state.chunks = [chunks[i] for i in keep]
    emb = st.session_state.dense_emb
    st.session_state.dense_emb = emb[keep] if (emb is not None and keep) else None
    st.session_state.docs.pop(doc_id, None)
    rebuild_index()


def clear_all_docs() -> None:
    st.session_state.docs = {}
    st.session_state.chunks = []
    st.session_state.dense_emb = None
    st.session_state.last_ingest_events = []
    st.session_state.last_ingest_ms = 0.0
    rebuild_index()


def run_ingestion(files, cfg: dict) -> None:
    payload = [(f.name, f.getvalue()) for f in files]
    existing_ids = set(st.session_state.docs.keys())

    with st.status("Running multithreaded ingestion...", expanded=True) as status:
        results, parse_ms = ingest_files_parallel(
            payload, existing_ids, chunk_size=cfg["chunk"], overlap=cfg["overlap"]
        )

        new_chunks: list[dict] = []
        indexed_docs = 0
        for res in results:
            if res.status == "indexed":
                indexed_docs += 1
                new_chunks.extend(res.chunks)
                st.write(f"Indexed **{res.name}** — {res.passages} passages ({res.elapsed_ms:.0f} ms)")
            elif res.status == "duplicate":
                st.write(f"Skipped **{res.name}** — {res.message}")
            else:
                st.write(f"Issue with **{res.name}** — {res.message}")

        dense_note = ""
        new_dense = None
        want_dense = (
            cfg["provider"] == "Gemini"
            and cfg["retrieval_mode"] != "Hybrid Local (Instant)"
            and bool(cfg["key"])
            and bool(new_chunks)
        )
        if want_dense:
            st.write(f"Embedding {len(new_chunks)} passages in parallel...")
            try:
                new_dense = embed_texts_gemini_parallel(
                    cfg["key"], cfg["embed_model"], [c["text"] for c in new_chunks], "RETRIEVAL_DOCUMENT"
                )
            except Exception as exc:  # noqa: BLE001
                new_dense = None
                dense_note = f"Dense embeddings skipped ({explain_error(exc, 'Gemini')}); using Instant Hybrid."
                st.warning(dense_note)

        # Merge chunks & dense matrix cleanly
        if new_chunks:
            cur_dense = st.session_state.dense_emb
            if new_dense is not None:
                if cur_dense is None and not st.session_state.chunks:
                    st.session_state.dense_emb = new_dense
                elif cur_dense is not None and cur_dense.shape[1] == new_dense.shape[1]:
                    st.session_state.dense_emb = np.vstack([cur_dense, new_dense])
                else:
                    # Shape mismatch or earlier chunks had no dense embeddings -> drop dense for consistency
                    st.session_state.dense_emb = None
            elif cur_dense is not None:
                # Earlier chunks had dense embeddings but new ones don't -> clear dense so index stays consistent
                st.session_state.dense_emb = None

            st.session_state.chunks.extend(new_chunks)
            for res in results:
                if res.status == "indexed":
                    st.session_state.docs[res.doc_id] = {
                        "name": res.name,
                        "pages": res.pages,
                        "passages": res.passages,
                        "chars": res.chars,
                        "ms": res.elapsed_ms,
                    }

        idx_ms = rebuild_index()
        total_ms = parse_ms + idx_ms
        st.session_state.last_ingest_events = results
        st.session_state.last_ingest_ms = total_ms

        if indexed_docs > 0:
            msg = f"Indexed {indexed_docs} file(s), {len(new_chunks)} passages in {total_ms:.0f} ms"
            status.update(label=msg, state="complete", expanded=False)
            st.session_state.ingest_toast = msg
            st.session_state.uploader_key += 1
        else:
            status.update(label="No new passages added", state="complete", expanded=True)


def transcript_markdown() -> str:
    lines = [f"# {BRAND_NAME} Conversation", ""]
    for m in st.session_state.messages:
        who = "You" if m["role"] == "user" else BRAND_NAME
        lines += [f"### {who}", "", m["content"], ""]
        if m.get("sources"):
            lines.append("**Sources:**")
            for s in m["sources"]:
                loc = s["doc"] + (f", page {s['page']}" if s.get("page") else "")
                pct = int(round(s["score"] * 100))
                lines.append(f"- `[{s['n']}]` {loc} ({pct}% match)")
            lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# UI Rendering Components
# --------------------------------------------------------------------------

def render_sources(sources: list[dict], query: str = "") -> None:
    if not sources:
        return
    with st.expander(f"Grounded Sources ({len(sources)} passages)", expanded=False):
        for s in sources:
            pct = int(round(max(0.0, min(1.0, s["score"])) * 100))
            loc = html.escape(s["doc"]) + (f" · Page {s['page']}" if s.get("page") else "")
            body_html = highlight_passage_html(s["text"], query or s.get("query", ""))
            signals = []
            if s.get("dense_score", 0.0) > 0:
                signals.append(f"Semantic {int(round(s['dense_score'] * 100))}%")
            signals.append(f"BM25 {int(round(s.get('bm25_score', 0.0) * 100))}%")
            signals.append(f"N-Gram {int(round(s.get('ngram_score', 0.0) * 100))}%")
            sig_text = " · ".join(signals)

            st.markdown(
                f'<div class="src-card">'
                f'<div class="src-top">'
                f'<span class="src-id">{s["n"]}</span>'
                f'<span class="src-name">{loc}</span>'
                f'<span class="src-score">{pct}% match</span>'
                f'</div>'
                f'<div class="src-bar"><div style="width:{pct}%"></div></div>'
                f'<div class="src-text">{body_html}</div>'
                f'<div style="margin-top:.45rem;font-size:.74rem;color:var(--muted);">{html.escape(sig_text)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def render_sidebar() -> dict:
    with st.sidebar:
        st.markdown(
            '<div class="fo-brand-wrap">'
            f'<div class="fo-brand-mark">{BRAND_LOGO_SVG}</div>'
            f'<div><div class="fo-brand">{BRAND_NAME}</div>'
            '<div class="fo-brand-sub">Multithreaded RAG Studio</div></div>'
            '</div>',
            unsafe_allow_html=True,
        )

        # Theme switcher with live color swatches
        theme_names = list(THEMES.keys())
        if st.session_state.theme not in THEMES:
            st.session_state.theme = theme_names[0]
        selected_theme = st.selectbox(
            "Theme",
            theme_names,
            index=theme_names.index(st.session_state.theme),
            label_visibility="collapsed",
        )
        if selected_theme != st.session_state.theme:
            st.session_state.theme = selected_theme
            st.rerun()

        active_pal = THEMES[st.session_state.theme]
        st.markdown(
            f'<div class="fo-swatch-row">'
            f'<span class="fo-swatch" style="background:{active_pal["bg"]};"></span>'
            f'<span class="fo-swatch" style="background:{active_pal["accent"]};"></span>'
            f'<span class="fo-swatch" style="background:{active_pal["accent2"]};"></span>'
            f'<span>{html.escape(st.session_state.theme)}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Provider & Connection
        st.markdown('<div class="fo-side-title">AI Provider & Key</div>', unsafe_allow_html=True)

        prov_keys = list(PROVIDERS.keys())
        provider = st.selectbox(
            "Provider",
            prov_keys,
            index=prov_keys.index(st.session_state.provider) if st.session_state.provider in prov_keys else 0,
            format_func=lambda p: PROVIDERS[p]["label"],
        )
        if provider != st.session_state.provider:
            st.session_state.provider = provider
            st.session_state.model_choice = PROVIDERS[provider]["models"][0]
            st.session_state.conn_status = None

        raw_key = st.text_input(
            f"{provider} API Key",
            value=st.session_state.api_key_saved,
            type="password",
            placeholder=f"Paste key ({PROVIDERS[provider]['key_hint']})",
            help=f"Key stays in session memory only. Get one at {PROVIDERS[provider]['key_url']}",
        ).strip()

        if raw_key != st.session_state.api_key_saved:
            st.session_state.api_key_saved = raw_key
            st.session_state.conn_status = None
            detected = detect_provider_from_key(raw_key)
            if detected and detected != st.session_state.provider:
                st.session_state.provider = detected
                st.session_state.model_choice = PROVIDERS[detected]["models"][0]
                st.rerun()

        model_options = PROVIDERS[st.session_state.provider]["models"] + ["Custom..."]
        cur_choice = st.session_state.model_choice if st.session_state.model_choice in model_options else model_options[0]
        selected_opt = st.selectbox("Model", model_options, index=model_options.index(cur_choice))
        st.session_state.model_choice = selected_opt
        if selected_opt == "Custom...":
            active_model = st.text_input(
                "Custom model ID",
                value=st.session_state.custom_model or PROVIDERS[st.session_state.provider]["models"][0],
            ).strip()
            st.session_state.custom_model = active_model
        else:
            active_model = selected_opt

        c1, c2 = st.columns([1.2, 1])
        with c1:
            if st.button("Verify Key", disabled=not raw_key, use_container_width=True):
                with st.spinner("Testing..."):
                    ok, ms, msg = test_provider_connection(st.session_state.provider, raw_key, active_model)
                st.session_state.conn_status = (ok, msg)
        with c2:
            if st.session_state.conn_status is not None:
                ok, _ = st.session_state.conn_status
                st.markdown(
                    f'<div style="padding:.42rem .55rem;border-radius:8px;text-align:center;font-size:.78rem;font-weight:700;'
                    f'background:var({"--good_bg" if ok else "--bad_bg"});color:var({"--good" if ok else "--bad"});">'
                    f'{"Ready" if ok else "Failed"}</div>',
                    unsafe_allow_html=True,
                )

        if st.session_state.conn_status is not None:
            ok, msg = st.session_state.conn_status
            cls = "fo-banner-good" if ok else "fo-banner-bad"
            st.markdown(f'<div class="fo-banner {cls}">{html.escape(msg)}</div>', unsafe_allow_html=True)

        # Document Library
        st.markdown('<div class="fo-side-title">Document Library</div>', unsafe_allow_html=True)
        files = st.file_uploader(
            "Upload documents",
            type=sorted(SUPPORTED_EXTENSIONS),
            accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_key}",
            label_visibility="collapsed",
        )

        # Settings (placed cleanly before ingestion so chunk/retrieval settings feed ingestion)
        with st.expander("Retrieval & Tuning", expanded=False):
            retrieval_modes = ["Hybrid Local (Instant)"]
            if st.session_state.provider == "Gemini":
                retrieval_modes.append("Gemini Dense + BM25 Hybrid")
            r_idx = (
                retrieval_modes.index(st.session_state.retrieval_mode)
                if st.session_state.retrieval_mode in retrieval_modes
                else 0
            )
            retrieval_mode = st.selectbox("Search Engine", retrieval_modes, index=r_idx)
            st.session_state.retrieval_mode = retrieval_mode
            embed_model = st.text_input("Gemini Embedding Model", value="gemini-embedding-001", disabled=(st.session_state.provider != "Gemini"))
            top_k = st.slider("Passages per answer", 1, 12, 5)
            min_score = st.slider("Minimum relevance", 0.0, 0.70, 0.12, 0.02)
            temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
            chunk = st.slider("Chunk length (chars)", 400, 2000, 1000, 100)
            overlap = st.slider("Chunk overlap (chars)", 0, 400, 150, 25)
            followups = st.toggle("Smart follow-up rewrite", value=True, help="Rewrites pronoun-heavy follow-ups automatically.")
            show_sources = st.toggle("Show grounded sources", value=True)

        cfg = {
            "provider": st.session_state.provider,
            "key": raw_key,
            "model": active_model,
            "embed_model": embed_model.strip() or "gemini-embedding-001",
            "retrieval_mode": st.session_state.retrieval_mode,
            "top_k": top_k,
            "min_score": min_score,
            "temperature": temperature,
            "chunk": chunk,
            "overlap": min(overlap, chunk // 2),
            "followups": followups,
            "show_sources": show_sources,
        }

        if st.button(
            "Index Documents",
            type="primary",
            icon=":material/bolt:",
            disabled=not files,
            use_container_width=True,
        ):
            run_ingestion(files, cfg)
            st.rerun()

        if st.session_state.docs:
            doc_items = list(st.session_state.docs.items())
            for doc_id, d in doc_items:
                pages = f"{d['pages']}p · " if d["pages"] > 1 else ""
                ext = d["name"].rsplit(".", 1)[-1].upper() if "." in d["name"] else "DOC"
                col_info, col_del = st.columns([5, 1.3], vertical_alignment="center")
                with col_info:
                    st.markdown(
                        f'<div class="fo-doc">'
                        f'<div class="fo-doc-head"><span class="fo-ext-pill">{html.escape(ext)}</span><b>{html.escape(d["name"])}</b></div>'
                        f'<span class="fo-doc-meta">{pages}{d["passages"]} passages · {d["ms"]:.0f} ms</span></div>',
                        unsafe_allow_html=True,
                    )
                with col_del:
                    st.button(
                        "×",
                        key=f"rm_{doc_id}",
                        on_click=remove_doc,
                        args=(doc_id,),
                        help=f"Remove {d['name']}",
                        use_container_width=True,
                    )

            if len(doc_items) > 1:
                st.button(
                    "Clear All Documents",
                    on_click=clear_all_docs,
                    icon=":material/delete_sweep:",
                    use_container_width=True,
                )

        # Scope filter
        allowed_doc_ids = None
        if len(st.session_state.docs) > 1:
            st.markdown('<div class="fo-side-title">Search Scope</div>', unsafe_allow_html=True)
            doc_map = {d["name"]: did for did, d in st.session_state.docs.items()}
            chosen_names = st.multiselect(
                "Filter documents",
                options=list(doc_map.keys()),
                default=[],
                placeholder="All documents",
                label_visibility="collapsed",
            )
            if chosen_names:
                allowed_doc_ids = {doc_map[n] for n in chosen_names}
        cfg["allowed_doc_ids"] = allowed_doc_ids

        # Conversation Actions
        st.markdown('<div class="fo-side-title">Conversation</div>', unsafe_allow_html=True)
        if st.session_state.messages:
            st.download_button(
                "Export Markdown",
                transcript_markdown(),
                file_name="prismrag-conversation.md",
                mime="text/markdown",
                icon=":material/download:",
                use_container_width=True,
            )
            if st.button("Clear Chat", icon=":material/restart_alt:", use_container_width=True):
                st.session_state.messages = []
                st.session_state.last_latency = None
                st.rerun()
        else:
            st.caption("Ask a question to start a session.")

    return cfg


def render_header(cfg: dict) -> None:
    has_key = bool(cfg["key"])
    dot_cls = "fo-dot-good" if has_key else "fo-dot-warn"
    badge_txt = f"{cfg['provider']} · {cfg['model']}" if has_key else "Local Search Ready · Add Key for AI"

    st.markdown(
        '<div class="fo-hero-card">'
        '<div class="fo-accent-line"></div>'
        '<div class="fo-hero">'
        '<div class="fo-hero-left">'
        f'<div class="fo-logo-tile">{BRAND_LOGO_SVG}</div>'
        '<div>'
        f'<h1 class="fo-title">{APP_TITLE}</h1>'
        '<p class="fo-sub">Multithreaded indexing, hybrid vector + BM25 search, and citation-grounded answers.</p>'
        '</div>'
        '</div>'
        f'<div class="fo-badge-pill"><span class="fo-dot {dot_cls}"></span>{html.escape(badge_txt)}</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    docs_count = len(st.session_state.docs)
    chunks_count = len(st.session_state.chunks)
    engine_label = "Hybrid + Dense" if st.session_state.dense_emb is not None else "BM25 + N-Gram"
    vocab_n = len(st.session_state.index.idf)
    last_lat = st.session_state.last_latency or (
        f"{st.session_state.last_ingest_ms:.0f} ms ingest" if st.session_state.last_ingest_ms else "Ready"
    )

    st.markdown(
        '<div class="fo-stats">'
        f'<div class="fo-stat"><div class="fo-stat-label">Documents</div><div class="fo-stat-val">{docs_count}</div><div class="fo-stat-sub">PDF · DOCX · TXT · MD</div></div>'
        f'<div class="fo-stat"><div class="fo-stat-label">Passages</div><div class="fo-stat-val">{chunks_count}</div><div class="fo-stat-sub">{vocab_n} indexed terms</div></div>'
        f'<div class="fo-stat"><div class="fo-stat-label">Search Engine</div><div class="fo-stat-val">{engine_label}</div><div class="fo-stat-sub">Multithreaded NumPy</div></div>'
        f'<div class="fo-stat"><div class="fo-stat-label">Telemetry</div><div class="fo-stat-val">{html.escape(last_lat)}</div><div class="fo-stat-sub">Pooled streaming I/O</div></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(has_docs: bool, has_key: bool) -> None:
    if not has_docs:
        st.markdown(
            '<div class="fo-empty">'
            '<h3>Start in 3 quick steps</h3>'
            f'<p class="fo-empty-lead">{BRAND_NAME} indexes your documents concurrently in memory and grounds every answer with highlighted passage citations.</p>'
            '<div class="fo-steps">'
            '<div class="fo-step"><div class="fo-step-num">1</div><b>Upload Files</b><p>Drop PDF, DOCX, TXT, MD, CSV, or JSON files in the sidebar and click <b>Index Documents</b>.</p></div>'
            '<div class="fo-step"><div class="fo-step-num">2</div><b>Connect AI Key</b><p>Paste a Groq (<code>gsk_...</code>) or Gemini (<code>AIza...</code>) key — provider auto-detects instantly.</p></div>'
            '<div class="fo-step"><div class="fo-step-num">3</div><b>Ask & Verify</b><p>Stream grounded answers in milliseconds with inline citations and highlighted source passages.</p></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    elif not has_key:
        st.markdown(
            '<div class="fo-banner fo-banner-warn">'
            'Your documents are indexed and searchable! Paste a Groq or Gemini API key in the sidebar to ask AI questions, '
            'or switch to <b>Explorer & Instant Search</b> above to search passages immediately without a key.'
            '</div>',
            unsafe_allow_html=True,
        )


def execute_rag_turn(prompt: str, cfg: dict, history: list[dict]) -> None:
    """Run retrieval (with optional follow-up rewrite) and stream grounded response."""
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    t_start = time.perf_counter()
    sources: list[dict] = []
    answer = ""
    meta_info = ""

    with st.chat_message("assistant", avatar=":material/auto_awesome:"):
        try:
            t_ret0 = time.perf_counter()
            idx: HybridIndex = st.session_state.index

            # Run follow-up rewrite (only if needed) + optional query embedding
            query = (
                rewrite_followup_query(cfg["provider"], cfg["key"], cfg["model"], history, prompt)
                if cfg["followups"]
                else prompt
            )

            q_emb = None
            if st.session_state.dense_emb is not None and cfg["provider"] == "Gemini":
                try:
                    q_emb = embed_texts_gemini_parallel(
                        cfg["key"], cfg["embed_model"], [query], "RETRIEVAL_QUERY"
                    )[0]
                except Exception:  # noqa: BLE001
                    q_emb = None

            hits = idx.search(
                query,
                top_k=cfg["top_k"],
                min_score=cfg["min_score"],
                query_emb=q_emb,
                allowed_doc_ids=cfg.get("allowed_doc_ids"),
            )
            # Soft fallback if strict threshold filtered out relevant hits
            if not hits and cfg["min_score"] > 0.05:
                hits = idx.search(
                    query,
                    top_k=cfg["top_k"],
                    min_score=0.05,
                    query_emb=q_emb,
                    allowed_doc_ids=cfg.get("allowed_doc_ids"),
                )

            # For broad summary/overview prompts (e.g. Quick Prompts), fill up with representative passages
            if is_broad_summary_query(query) and len(hits) < cfg["top_k"]:
                existing_idx = {h.index for h in hits}
                extra = sample_representative_hits(
                    st.session_state.chunks,
                    top_k=cfg["top_k"] - len(hits),
                    allowed_doc_ids=cfg.get("allowed_doc_ids"),
                    existing_indices=existing_idx,
                )
                hits.extend(extra)

            ret_ms = (time.perf_counter() - t_ret0) * 1000

            if not hits:
                answer = (
                    "No passages in the selected documents matched closely enough. "
                    "Try rephrasing your question, clearing the document filter, or lowering Minimum relevance in Retrieval & Tuning."
                )
                st.markdown(answer)
            else:
                passages = [st.session_state.chunks[h.index] for h in hits]
                sources = [
                    {
                        "n": n,
                        "doc": c["doc"],
                        "page": c.get("page"),
                        "score": h.score,
                        "bm25_score": h.bm25_score,
                        "ngram_score": h.ngram_score,
                        "dense_score": h.dense_score,
                        "text": c["text"],
                        "query": query,
                    }
                    for n, (c, h) in enumerate(zip(passages, hits), 1)
                ]

                t_gen0 = time.perf_counter()
                answer = st.write_stream(
                    stream_rag_answer(
                        cfg["provider"],
                        cfg["key"],
                        cfg["model"],
                        prompt,
                        passages,
                        history,
                        cfg["temperature"],
                    )
                )
                if not isinstance(answer, str):
                    answer = "".join(str(x) for x in answer)
                if not answer.strip():
                    answer = "No response was generated. Please try again."
                gen_s = time.perf_counter() - t_gen0
                total_s = time.perf_counter() - t_start
                meta_info = f"{ret_ms:.0f} ms search · {gen_s:.2f} s stream · {cfg['model']}"
                st.session_state.last_latency = f"{total_s:.2f} s"

                st.markdown(
                    f'<div class="fo-meta-row">'
                    f'<span class="fo-chip fo-chip-accent">{len(sources)} sources</span>'
                    f'<span class="fo-chip">{ret_ms:.0f} ms retrieval</span>'
                    f'<span class="fo-chip">{gen_s:.2f} s generation</span>'
                    f'<span class="fo-chip">{html.escape(cfg["model"])}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                if cfg["show_sources"]:
                    render_sources(sources, query)

        except Exception as exc:  # noqa: BLE001
            answer = explain_error(exc, cfg["provider"])
            st.error(answer)
            sources = []

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
        "meta": meta_info,
    })
    st.rerun()


def render_chat_view(cfg: dict) -> None:
    has_docs = bool(st.session_state.docs)
    has_key = bool(cfg["key"])
    ready = has_docs and has_key
    queued_prompt = st.session_state.pop("pending_prompt", None)

    if not ready:
        render_empty_state(has_docs, has_key)

    # Render history
    for m in st.session_state.messages:
        avatar = ":material/person:" if m["role"] == "user" else ":material/auto_awesome:"
        with st.chat_message(m["role"], avatar=avatar):
            st.markdown(m["content"])
            if m["role"] == "assistant":
                if m.get("meta"):
                    parts = m["meta"].split(" · ")
                    chips = "".join(f'<span class="fo-chip">{html.escape(p)}</span>' for p in parts)
                    st.markdown(f'<div class="fo-meta-row">{chips}</div>', unsafe_allow_html=True)
                if cfg["show_sources"] and m.get("sources"):
                    render_sources(m["sources"])

    # Quick action bar when conversation has messages
    if ready and st.session_state.messages and not queued_prompt:
        col_regen, _ = st.columns([1.4, 4])
        with col_regen:
            if st.button("Regenerate Last Answer", icon=":material/refresh:"):
                msgs = st.session_state.messages
                last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), None)
                if last_user:
                    if msgs and msgs[-1]["role"] == "assistant":
                        msgs.pop()
                    if msgs and msgs[-1]["role"] == "user":
                        msgs.pop()
                    st.session_state.pending_prompt = last_user
                    st.rerun()

    # Suggestion chips before first message
    SUGGESTIONS = [
        "Summarize the key points",
        "List important terms & definitions",
        "What conclusions or recommendations are made?",
        "Extract key numbers, dates, and facts",
    ]
    if ready and not st.session_state.messages and not queued_prompt:
        st.caption("Quick prompts")
        cols = st.columns(2)
        for idx, text in enumerate(SUGGESTIONS):
            if cols[idx % 2].button(text, key=f"sg_{idx}", use_container_width=True):
                st.session_state.pending_prompt = text
                st.rerun()

    typed = st.chat_input(
        "Ask a question about your documents..." if ready else "Upload documents and add an API key to ask AI questions...",
        disabled=not ready,
    )
    prompt = queued_prompt or typed
    if prompt:
        history = list(st.session_state.messages)
        execute_rag_turn(prompt, cfg, history)


def render_explorer_view(cfg: dict) -> None:
    st.subheader("Instant Passage Search & Explorer")
    if not st.session_state.chunks:
        st.info("Upload and index one or more documents in the sidebar to explore and search passages instantly (no API key required).")
        return

    c_q, c_doc = st.columns([2.2, 1])
    with c_q:
        search_q = st.text_input(
            "Instant keyword & hybrid search",
            placeholder="Type keywords, phrases, IDs, or concepts (runs locally in < 5ms)...",
        ).strip()
    with c_doc:
        doc_names = ["All documents"] + [d["name"] for d in st.session_state.docs.values()]
        selected_doc = st.selectbox("Filter by document", doc_names)

    allowed_ids = None
    if selected_doc != "All documents":
        allowed_ids = {did for did, d in st.session_state.docs.items() if d["name"] == selected_doc}

    if search_q:
        t0 = time.perf_counter()
        hits = st.session_state.index.search(
            search_q, top_k=15, min_score=0.04, allowed_doc_ids=allowed_ids
        )
        ms = (time.perf_counter() - t0) * 1000
        st.caption(f"Found {len(hits)} matching passage(s) in {ms:.2f} ms")
        if not hits:
            st.warning("No matching passages found for that query.")
            return
        for rank, h in enumerate(hits, 1):
            c = st.session_state.chunks[h.index]
            pct = int(round(h.score * 100))
            loc = html.escape(c["doc"]) + (f" · Page {c['page']}" if c.get("page") else "")
            body_html = highlight_passage_html(c["text"], search_q, max_chars=1200)
            st.markdown(
                f'<div class="src-card">'
                f'<div class="src-top"><span class="src-id">#{rank}</span>'
                f'<span class="src-name">{loc}</span>'
                f'<span class="src-score">{pct}% match</span></div>'
                f'<div class="src-bar"><div style="width:{pct}%"></div></div>'
                f'<div class="src-text">{body_html}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        filtered = [
            c for c in st.session_state.chunks
            if allowed_ids is None or c["doc_id"] in allowed_ids
        ]
        limit = min(30, len(filtered))
        st.caption(f"Showing first {limit} of {len(filtered)} indexed passage(s). Type a query above to search all passages.")
        for i, c in enumerate(filtered[:limit], 1):
            loc = html.escape(c["doc"]) + (f" · Page {c['page']}" if c.get("page") else "")
            body = html.escape(c["text"][:900]).replace("\n", " ") + ("..." if len(c["text"]) > 900 else "")
            st.markdown(
                f'<div class="src-card">'
                f'<div class="src-top"><span class="src-id">{i}</span>'
                f'<span class="src-name">{loc}</span>'
                f'<span class="src-score">{len(c["text"])} chars</span></div>'
                f'<div class="src-text">{body}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# --------------------------------------------------------------------------
# Entry Point
# --------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=":material/diamond:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    inject_css(st.session_state.theme)

    toast_msg = st.session_state.pop("ingest_toast", None)
    if toast_msg:
        st.toast(toast_msg, icon=":material/bolt:")

    cfg = render_sidebar()
    render_header(cfg)

    st.radio(
        "Workspace",
        ["Ask & Chat", "Explorer & Instant Search"],
        key="workspace_view",
        horizontal=True,
        label_visibility="collapsed",
    )

    if st.session_state.workspace_view == "Ask & Chat":
        render_chat_view(cfg)
    else:
        render_explorer_view(cfg)


if __name__ == "__main__":
    main()
