"""
UI package for CodeMate AI.
Contains Streamlit styling, sidebar controls, and dashboard views.
"""

from ui.sidebar import render_sidebar
from ui.styles import apply_custom_styles
from ui.views import (
    render_approval_card,
    render_code_viewer,
    render_diagnostics,
    render_metrics,
    render_status_badge,
    render_terminal_output,
    render_tool_timeline,
    render_welcome_screen,
)

__all__ = [
    "apply_custom_styles",
    "render_sidebar",
    "render_status_badge",
    "render_welcome_screen",
    "render_metrics",
    "render_terminal_output",
    "render_diagnostics",
    "render_tool_timeline",
    "render_code_viewer",
    "render_approval_card",
]
