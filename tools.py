"""Tool layer: the functions the model is allowed to call.

Two halves make tool calling work:

  1. TOOL_SCHEMAS — JSON descriptions sent to the model. The model reads
     the "description" text to decide *when* to use a tool and what
     arguments to pass. It never sees our Python code — only these schemas.

  2. Real functions + DISPATCH — when the model emits a tool call
     (a name + a JSON string of arguments), run_tool() looks the name up
     in DISPATCH and calls the matching function.

Important convention: every function returns a STRING. Whatever we return
is sent back to the model as the tool result — including error messages.
That's deliberate: instead of crashing on a bad path, the model reads the
error and can retry with a corrected call.
"""

import json
from pathlib import Path

from config import MAX_DIR_ENTRIES, MAX_FILE_CHARS, WORKSPACE_ROOT


def _safe_path(path: str) -> Path:
    """Resolve `path` inside the workspace; reject anything that escapes.

    The model can ask for ANY path, including "../../Windows/win.ini".
    This is the single security gate that keeps it inside WORKSPACE_ROOT.
    """
    # WORKSPACE_ROOT / path joins the two, then .resolve() normalizes the
    # result: ".." segments collapse, "." disappears, symlinks resolve.
    p = (WORKSPACE_ROOT / path).resolve()
    try:
        # relative_to() raises ValueError if p is NOT inside WORKSPACE_ROOT
        # — i.e. the resolved path escaped the sandbox.
        p.relative_to(WORKSPACE_ROOT)
    except ValueError:
        # PermissionError propagates up to run_tool(), which turns it into
        # an "error: ..." string the model can read and react to.
        raise PermissionError(f"path escapes workspace: {path}")
    return p


def read_file(path: str) -> str:
    """Return the text content of a file inside the workspace."""
    p = _safe_path(path)
    if not p.is_file():
        # Missing file, or the path is a directory — report, don't crash.
        return f"error: not a file: {path}"
    # errors="replace" swaps undecodable bytes for '?' so a binary file
    # can't kill the read with a UnicodeDecodeError.
    text = p.read_text(encoding="utf-8", errors="replace")
    if len(text) > MAX_FILE_CHARS:
        # Cap output to protect the model's limited context window.
        return text[:MAX_FILE_CHARS] + f"\n...[truncated at {MAX_FILE_CHARS} chars]"
    return text


def write_file(path: str, content: str) -> str:
    """Create or overwrite a file inside the workspace."""
    p = _safe_path(path)
    # mkdir(parents=True, exist_ok=True) creates any missing folders along
    # the path (e.g. "notes/a/b.txt") and doesn't complain if they exist.
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    # A short confirmation becomes the tool result the model sees.
    return f"wrote {len(content)} chars to {path}"


def list_dir(path: str = ".") -> str:
    """List the entries of a directory, one per line, dirs first."""
    p = _safe_path(path)
    if not p.is_dir():
        return f"error: not a directory: {path}"
    # Sort key: (e.is_file(), name) — False (dirs) sorts before True
    # (files), and names sort alphabetically within each group.
    entries = sorted(p.iterdir(), key=lambda e: (e.is_file(), e.name.lower()))
    # Trailing "/" marks directories so the model can tell them from files.
    lines = [e.name + ("/" if e.is_dir() else "") for e in entries[:MAX_DIR_ENTRIES]]
    if len(entries) > MAX_DIR_ENTRIES:
        lines.append(f"...[{len(entries) - MAX_DIR_ENTRIES} more]")
    return "\n".join(lines) or "(empty)"


# ----------------------------------------------------------------------------
# Tool schemas — what we SEND to the model (OpenAI function-calling format).
#
# Each schema is {"type": "function", "function": {...}} where the inner
# object holds:
#   name        — identifier the model uses in its tool call
#   description — natural language the model reads to decide when/how to
#                 call; better descriptions = better tool use
#   parameters  — JSON Schema describing the argument object; "required"
#                 lists args the model must supply
# ----------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file in the workspace. Large files are truncated.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to workspace root"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write (create or overwrite) a text file in the workspace. Parent directories are created automatically.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to workspace root"},
                    "content": {"type": "string", "description": "Full file content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List entries in a workspace directory. Directories are shown with a trailing '/'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path relative to workspace root", "default": "."},
                },
            },
        },
    },
]

# Name string -> Python function. When the model says "call read_file",
# this table is how we find the actual code to run.
DISPATCH = {
    "read_file": read_file,
    "write_file": write_file,
    "list_dir": list_dir,
}


def run_tool(name: str, arguments_json: str) -> str:
    """Execute one tool call and return its result as a string.

    Called once per tool call the model requests. NEVER raises — every
    failure path returns an "error: ..." string, which goes back to the
    model as the tool result so it can see what went wrong and retry.
    """
    fn = DISPATCH.get(name)
    if fn is None:
        return f"error: unknown tool: {name}"
    try:
        # The model sends arguments as a JSON STRING (e.g. '{"path": "."}'),
        # not a dict — we must parse it ourselves. "or {}" covers the rare
        # case of an empty/missing arguments field.
        kwargs = json.loads(arguments_json or "{}")
    except json.JSONDecodeError as e:
        # Models occasionally emit malformed JSON; let it see the error.
        return f"error: invalid JSON arguments: {e}"
    try:
        # **kwargs unpacks the dict into keyword args: fn(path=".", ...)
        return str(fn(**kwargs))
    except Exception as e:
        # Anything else — sandbox violation, missing arg, OS error, etc.
        return f"error: {type(e).__name__}: {e}"
