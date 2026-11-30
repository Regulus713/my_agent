"""The agent: conversation memory, streaming, and the tool-use loop.

Mental model — the whole agent is a LIST of messages:

    [{"role": "system", ...}, {"role": "user", ...},
     {"role": "assistant", ...}, {"role": "tool", ...}, ...]

Each API call sends the ENTIRE list to the model; that's all the memory
it has. The "agentic" part is just a loop: send the conversation, get an
assistant turn back. If that turn contains tool calls, we run them, append
the results as "tool" messages, and send everything again — until the
model replies with plain text (it's done) or we hit a safety limit.
"""

import sys

from openai import OpenAI

from config import API_KEY, BASE_URL, MAX_TOOL_LOOPS, MODEL, SYSTEM_PROMPT
from tools import TOOL_SCHEMAS, run_tool

# ANSI escape codes for terminal colors. Writing "\033[90m" switches the
# terminal to dim gray; "\033[0m" resets all formatting. Used to show the
# model's reasoning and tool activity without mixing it into the answer.
DIM = "\033[90m"
RESET = "\033[0m"


def _emit(text: str, dim: bool = False) -> None:
    """Print `text` immediately (optionally dimmed), never crashing.

    Display is best-effort: on some Windows setups stdout is a pipe that
    can raise OSError mid-write. A display glitch must not kill the agent
    loop, so failures degrade to plain ASCII and finally to silence.
    """
    s = f"{DIM}{text}{RESET}" if dim else text
    try:
        sys.stdout.write(s)
        sys.stdout.flush()  # push it out NOW — don't buffer streamed tokens
    except OSError:
        # stdout can be an odd pipe on Windows; never let display fail the loop
        try:
            # Retry with every non-ASCII char replaced by '?' — works almost
            # anywhere even when the raw write failed.
            sys.stdout.write(s.encode("ascii", "replace").decode("ascii"))
        except OSError:
            pass


class Agent:
    """One conversation: message history + the loop that talks to the model."""

    def __init__(self):
        try:
            # Windows consoles often default to cp1252, which can't encode
            # many characters a model might emit (emoji, CJK). Reconfiguring
            # to UTF-8 makes writes safe; errors="replace" is a last resort.
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            # reconfigure() doesn't exist on some stdout objects (e.g. a
            # StringIO in tests) — fine, writes just stay as they are.
            pass
        # OpenAI client pointed at LM Studio instead of api.openai.com.
        self.client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
        self.reset()

    def reset(self):
        """Clear conversation history back to just the system prompt."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def chat(self, text: str) -> None:
        """Handle one user turn: stream the reply, run any tools, repeat.

        Flow per iteration:

            messages + tools --POST--> model
                                   |
                            stream events back
                                   |
                    +------ tool_calls? ------+
                    | no                      | yes
                    v                         v
              save assistant            save assistant msg with
              text, done                tool_calls, execute each,
                                        append "tool" results,
                                        loop again
        """
        self.messages.append({"role": "user", "content": text})
        for _ in range(MAX_TOOL_LOOPS):
            # One complete assistant turn (may be text, tool calls, or both).
            content, tool_calls = self._stream_once()
            if not tool_calls:
                # Plain text answer — the model is done. Save and return.
                self.messages.append({"role": "assistant", "content": content})
                return
            # The API requires the assistant message that REQUESTED the
            # tools to appear in history before the tool results — we echo
            # it back with content=None when the model produced no text.
            self.messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": tool_calls,
                }
            )
            for tc in tool_calls:
                fn = tc["function"]
                # arguments arrive as a JSON string; run_tool parses it.
                result = run_tool(fn["name"], fn["arguments"])
                # Show the user what just happened, dimmed and capped so a
                # huge file read doesn't flood the terminal.
                preview = result if len(result) <= 200 else result[:200] + "..."
                _emit(f"[tool] {fn['name']}({fn['arguments']}) -> {preview}\n", dim=True)
                # Each result is linked to its call by tool_call_id — the
                # model uses the id to match results to calls it made.
                self.messages.append(
                    {"role": "tool", "tool_call_id": tc["id"], "content": result}
                )
            # Loop: the model now sees the tool results and decides whether
            # to call more tools or answer in text.
        # Ran out of iterations — almost certainly a model malfunction.
        _emit(f"\n[stopped: hit max tool loops ({MAX_TOOL_LOOPS})]")

    def _stream_once(self):
        """Make one streaming completion; return (text, tool_calls).

        With stream=True the API yields many small events instead of one
        response. Each event carries a "delta" — only the NEW piece since
        the last event:

          delta.content            — fragment of the answer text
          delta.reasoning_content  — fragment of Qwen3's chain-of-thought
                                     (a LM Studio extension, not standard)
          delta.tool_calls         — fragments of tool calls

        Tool calls are the tricky part: a call's id, name, and arguments
        arrive as STRING CHUNKS spread across many events, keyed by an
        "index" (0, 1, ... for parallel calls). We concatenate all chunks
        per index to rebuild the complete calls.
        """
        stream = self.client.chat.completions.create(
            model=MODEL,
            messages=self.messages,
            tools=TOOL_SCHEMAS,  # advertise available tools to the model
            stream=True,         # request server-sent events
        )
        content_parts = []   # collected text fragments -> full reply
        tool_calls = {}      # index -> tool call being assembled
        printed_anything = False
        for event in stream:
            if not event.choices:
                continue  # rare bookkeeping event with no delta
            delta = event.choices[0].delta
            # Reasoning (chain-of-thought): shown dimmed live, but NOT
            # saved into content — it's "thinking", not the answer.
            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning:
                _emit(reasoning, dim=True)
                printed_anything = True
            if delta.content:
                _emit(delta.content)
                printed_anything = True
                content_parts.append(delta.content)
            for tc in delta.tool_calls or []:
                # setdefault fetches the slot for this call index, creating
                # an empty skeleton on first sight of it.
                slot = tool_calls.setdefault(
                    tc.index,
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                # Each field arrives piecemeal — e.g. arguments might come
                # as '{"pa', 'th": "', 'abc', '"}' — so we CONCATENATE, not
                # assign.
                if tc.id:
                    slot["id"] += tc.id
                if tc.function:
                    if tc.function.name:
                        slot["function"]["name"] += tc.function.name
                    if tc.function.arguments:
                        slot["function"]["arguments"] += tc.function.arguments
        if printed_anything:
            _emit("\n")  # end the line the streamed text was printed on
        # Emit calls in index order (they were created in arrival order
        # anyway, but index order is the spec'd sequence).
        return "".join(content_parts), [tool_calls[i] for i in sorted(tool_calls)]
