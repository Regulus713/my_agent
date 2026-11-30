"""Entry point: the interactive chat loop (a REPL).

Run it with:  .venv\\Scripts\\python main.py   (from the project folder)

REPL = Read-Eval-Print Loop: read a line of input, hand it to the agent,
print the reply, repeat — same shape as the Python interpreter itself.
"""

from openai import APIConnectionError

from agent import Agent
from config import BASE_URL, MODEL


def main():
    agent = Agent()

    # Startup banner so it's obvious which model/server this session uses.
    print(f"harness ready | model={MODEL} | {BASE_URL}")
    print("commands: /reset clears history, 'exit' quits")

    while True:
        try:
            # input() blocks until the user hits Enter; .strip() drops
            # surrounding whitespace/newlines.
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            # Ctrl-D / Ctrl-Z, or Ctrl-C while waiting for input -> quit
            # cleanly instead of dumping a traceback.
            break
        if not text:
            continue  # empty line: just re-prompt
        if text.lower() in ("exit", "quit"):
            break
        if text == "/reset":
            # Slash-commands are harness controls, not prompts for the model.
            agent.reset()
            print("[history cleared]")
            continue
        # Print the prefix WITHOUT a newline (end="") so the assistant's
        # streamed reply continues on the same line.
        print("assistant> ", end="", flush=True)
        try:
            agent.chat(text)
        except APIConnectionError:
            # The single most common failure: LM Studio isn't serving
            # (server stopped, or model unloaded). Everything else the
            # agent loop already handles internally.
            print(f"\n[cannot reach LM Studio at {BASE_URL} — is the server running with the model loaded?]")
        except KeyboardInterrupt:
            # Ctrl-C pressed DURING generation — interrupt the reply but
            # keep the REPL alive.
            print("\n[interrupted]")
    print("bye")


# Standard Python entry-point guard: only run main() when this file is
# executed directly (python main.py), not when something imports it.
if __name__ == "__main__":
    main()
