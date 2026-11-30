"""Configuration for the harness.

Every tunable knob lives in this one file: where the LLM server is,
which model to use, where the agent is allowed to touch the filesystem,
and the instruction that shapes its behavior. Nothing here is secret —
LM Studio runs locally and accepts any API key.
"""

import os
from pathlib import Path

# Where to reach LM Studio's OpenAI-compatible API.
# os.environ.get(name, default) reads an environment variable and falls
# back to the default, so you can override without editing code:
#   $env:LMSTUDIO_URL = "http://other-host:1234/v1"   (PowerShell)
BASE_URL = os.environ.get("LMSTUDIO_URL", "http://127.0.0.1:1234/v1")

# The OpenAI SDK refuses to send a request without an api_key, but LM
# Studio ignores whatever value we send — any non-empty string works.
API_KEY = "lm-studio"

# Model identifier, must match exactly what LM Studio reports.
# Check with: curl.exe http://127.0.0.1:1234/v1/models
MODEL = os.environ.get("LMSTUDIO_MODEL", "qwen3.8-27b-uncensored")

# Sandbox boundary: every file tool resolves paths against this directory
# and refuses anything that escapes it. __file__ is this config file's own
# path, so the root is the folder containing the project.
WORKSPACE_ROOT = Path(__file__).parent.resolve()

# Safety limit on the tool-use loop in agent.py. Each iteration lets the
# model make tool calls; if a conversation somehow loops forever (model
# keeps asking for tools without ever finishing), we bail out here.
MAX_TOOL_LOOPS = 12

# read_file() returns at most this many characters. A local 27B model has
# limited context (roughly 8k-32k tokens), so dumping a huge file into the
# conversation would push earlier messages out of the window.
MAX_FILE_CHARS = 20_000

# list_dir() returns at most this many entries, for the same reason.
MAX_DIR_ENTRIES = 500

# The system prompt: sent as the very first message of every conversation.
# It tells the model what it is, what tools it has, and how to behave.
# The model never "sees" our code — this text is its entire job description.
SYSTEM_PROMPT = (
    "You are a coding assistant running in a local harness. "
    "You can read, write, and list files inside the workspace directory "
    "using your tools. All paths are relative to the workspace root. "
    "Be concise. When you finish using tools, summarize what you did."
)
