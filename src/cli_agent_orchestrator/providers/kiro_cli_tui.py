"""Kiro CLI TUI v2 provider implementation.

Kiro CLI TUI v2 is an experimental full-screen terminal UI activated via ``--tui``.
It differs fundamentally from the classic Kiro CLI chat interface:

- **Input area**: Always visible at the bottom (omnipresent), never disappears
- **Responses**: Streamed with markdown rendering (syntax-highlighted code, tables)
- **Tool display**: Dedicated visual components per tool type with progress indicators
- **Approval UX**: Panel-based dropdown with Yes / Trust / No options (not inline [y/n/t])
- **Status bar**: Live status bar showing agent state (streaming, pending approval, error)

The provider detects the following terminal states:

- IDLE: Input area visible at bottom, no active processing
- PROCESSING: Streaming indicator or spinner visible, agent generating response
- COMPLETED: Response rendered + input area back to idle
- WAITING_USER_ANSWER: Approval panel visible with Yes / Trust / No options
- ERROR: Error indicator in status bar or output

References:
    https://kiro.dev/docs/cli/experimental/tui/
    https://kiro.dev/blog/new-look-for-cli/
"""

import logging
import re
import shlex
from typing import Optional

from cli_agent_orchestrator.clients.tmux import tmux_client
from cli_agent_orchestrator.models.terminal import TerminalStatus
from cli_agent_orchestrator.providers.base import BaseProvider
from cli_agent_orchestrator.utils.terminal import wait_for_shell, wait_until_status

logger = logging.getLogger(__name__)

# =============================================================================
# Regex Patterns for Kiro CLI TUI v2 Output Analysis
# =============================================================================

# Strip ANSI escape codes for clean text matching
ANSI_CODE_PATTERN = r"\x1b\[[0-9;]*m"

# TUI input area idle indicator — the omnipresent input box at the bottom.
# In TUI v2 the input prompt uses a right-pointing chevron (❯) or standard (>)
# followed by optional placeholder text. The pattern matches both variants.
# NOTE: These patterns are based on TUI v2 documentation and may need adjustment
# after testing with actual TUI output.
IDLE_PROMPT_PATTERN = r"(?:❯|>)\s*(?:Type a message|$)"

# Simplified pattern for log file monitoring (pipe-pane output)
IDLE_PROMPT_PATTERN_LOG = r"(?:❯|>)\s*"

# Number of bottom lines to scan for the idle prompt.
# TUI v2 renders the input box and status bar at the bottom; use enough lines
# to reliably find the prompt regardless of terminal height.
IDLE_PROMPT_TAIL_LINES = 20

# Approval panel — shown when a tool requires permission.
# TUI v2 shows a panel-based dropdown with Yes, Trust, and No options.
APPROVAL_PANEL_PATTERN = r"(?:Yes|Trust|No)\s*(?:Yes|Trust|No)"

# Processing/streaming indicator — visible while the agent is generating a response.
# TUI v2 shows a spinner (Braille dots) or "streaming" text during active processing.
PROCESSING_SPINNER_PATTERN = r"[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]"

# Error indicators in TUI v2 output
ERROR_INDICATORS = [
    "Kiro is having trouble responding right now",
    "Error:",
    "error:",
]

# Response content marker — TUI v2 renders responses with markdown.
# A completed response is followed by the idle input area returning to rest.
# We detect completion by finding response content + idle prompt in bottom lines.
RESPONSE_CONTENT_PATTERN = r"\S"  # Any non-whitespace content above the idle prompt


class KiroCliTuiProvider(BaseProvider):
    """Provider for Kiro CLI TUI v2 integration.

    Manages the lifecycle of a Kiro CLI TUI v2 session in a tmux window.
    TUI v2 is activated via the ``--tui`` flag and renders a full-screen
    interface with an omnipresent input area at the bottom.

    Attributes:
        terminal_id: Unique identifier for this terminal instance
        session_name: Name of the tmux session containing this terminal
        window_name: Name of the tmux window for this terminal
        _agent_profile: Name of the Kiro agent profile to use
    """

    def __init__(self, terminal_id: str, session_name: str, window_name: str, agent_profile: str):
        super().__init__(terminal_id, session_name, window_name)
        self._initialized = False
        self._agent_profile = agent_profile

    def initialize(self) -> bool:
        """Initialize Kiro CLI TUI v2 by starting kiro-cli chat --tui.

        Steps:
        1. Wait for shell prompt in the tmux window
        2. Send kiro-cli chat --agent {profile} --tui command
        3. Wait for TUI to reach IDLE state (input area visible)

        Returns:
            True if initialization completed successfully

        Raises:
            TimeoutError: If shell or TUI initialization times out
        """
        if not wait_for_shell(tmux_client, self.session_name, self.window_name, timeout=10.0):
            raise TimeoutError("Shell initialization timed out after 10 seconds")

        command = shlex.join(["kiro-cli", "chat", "--agent", self._agent_profile, "--tui"])
        tmux_client.send_keys(self.session_name, self.window_name, command)

        # TUI v2 takes longer to initialize than the classic interface due to
        # the full Ink/React render pipeline. Accept both IDLE and COMPLETED.
        if not wait_until_status(
            self, {TerminalStatus.IDLE, TerminalStatus.COMPLETED}, timeout=60.0
        ):
            raise TimeoutError("Kiro CLI TUI initialization timed out after 60 seconds")

        self._initialized = True
        return True

    def get_status(self, tail_lines: Optional[int] = None) -> TerminalStatus:
        """Get Kiro CLI TUI v2 status by analyzing terminal output.

        Status detection logic (priority order):
        1. No output → ERROR
        2. Approval panel visible (Yes/Trust/No) → WAITING_USER_ANSWER
        3. Processing spinner visible → PROCESSING
        4. Idle prompt in bottom lines → IDLE or COMPLETED
        5. No idle prompt → PROCESSING
        6. Error indicators → ERROR

        Args:
            tail_lines: Number of lines to capture from terminal history

        Returns:
            Current TerminalStatus enum value
        """
        output = tmux_client.get_history(self.session_name, self.window_name, tail_lines=tail_lines)

        if not output:
            return TerminalStatus.ERROR

        clean_output = re.sub(ANSI_CODE_PATTERN, "", output)
        all_lines = clean_output.strip().splitlines()
        bottom_lines = all_lines[-IDLE_PROMPT_TAIL_LINES:]
        bottom_text = "\n".join(bottom_lines)

        # Check for approval panel (highest priority — must respond to user)
        if re.search(APPROVAL_PANEL_PATTERN, bottom_text):
            return TerminalStatus.WAITING_USER_ANSWER

        # Check for active processing spinner
        if re.search(PROCESSING_SPINNER_PATTERN, bottom_text):
            return TerminalStatus.PROCESSING

        # Check for idle prompt in bottom lines
        has_idle_prompt = any(re.search(IDLE_PROMPT_PATTERN, line) for line in bottom_lines)

        if has_idle_prompt:
            # Determine IDLE vs COMPLETED by checking for response content above prompt
            prompt_idx = next(
                (i for i, line in enumerate(bottom_lines) if re.search(IDLE_PROMPT_PATTERN, line)),
                None,
            )
            content_above = bottom_lines[:prompt_idx] if prompt_idx else []
            has_response = any(
                re.search(RESPONSE_CONTENT_PATTERN, line) for line in content_above
            )
            return TerminalStatus.COMPLETED if has_response else TerminalStatus.IDLE

        # Check for errors
        if any(indicator.lower() in clean_output.lower() for indicator in ERROR_INDICATORS):
            return TerminalStatus.ERROR

        return TerminalStatus.PROCESSING

    def extract_last_message_from_script(self, script_output: str) -> str:
        """Extract the last agent response from TUI v2 terminal output.

        TUI v2 renders responses with markdown. Extraction strategy:
        1. Strip ANSI codes
        2. Find the idle prompt position in bottom lines (response boundary)
        3. Collect content above the idle prompt, skipping TUI chrome

        Args:
            script_output: Raw terminal output from tmux capture

        Returns:
            Extracted response text

        Raises:
            ValueError: If no response content can be extracted
        """
        clean_output = re.sub(ANSI_CODE_PATTERN, "", script_output)
        lines = clean_output.strip().splitlines()

        # Find the last idle prompt line (marks end of response)
        prompt_idx = None
        for i in range(len(lines) - 1, -1, -1):
            if re.search(IDLE_PROMPT_PATTERN, lines[i]):
                prompt_idx = i
                break

        if prompt_idx is None:
            raise ValueError("No Kiro CLI TUI idle prompt found — response may be incomplete")

        # Collect response lines above the idle prompt, skipping empty lines and TUI chrome
        response_lines = []
        for line in lines[:prompt_idx]:
            stripped = line.strip()
            if not stripped:
                continue
            # Skip approval panel chrome
            if re.search(APPROVAL_PANEL_PATTERN, stripped):
                continue
            # Skip spinner lines
            if re.search(PROCESSING_SPINNER_PATTERN, stripped):
                continue
            response_lines.append(stripped)

        if not response_lines:
            raise ValueError("Empty Kiro CLI TUI response — no content found above idle prompt")

        return "\n".join(response_lines).strip()

    def get_idle_pattern_for_log(self) -> str:
        """Return idle prompt pattern for log file monitoring."""
        return IDLE_PROMPT_PATTERN_LOG

    def exit_cli(self) -> str:
        """Exit Kiro CLI TUI v2 via Ctrl+D."""
        return "C-d"

    def cleanup(self) -> None:
        """Clean up Kiro CLI TUI v2 provider."""
        self._initialized = False
