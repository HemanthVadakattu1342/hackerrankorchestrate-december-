"""Structured calls to the authenticated Codex CLI; no API keys are read."""

import json
import os
import shutil
import subprocess
from pathlib import Path


class ReasoningError(RuntimeError):
    pass


def codex_command():
    for name in ("codex.cmd", "codex"):
        executable = shutil.which(name)
        if executable:
            return executable
    return None


def run_structured(prompt, schema_path, images=(), model=None, timeout=240):
    """Call Codex CLI and return its schema-validated JSON plus usage counters."""
    executable = codex_command()
    if not executable:
        raise ReasoningError("Codex CLI is unavailable")
    model = model or os.environ.get("CODEX_REASONING_MODEL", "gpt-6.3-astra")
    schema_path = Path(schema_path).resolve()
    image_paths = [Path(path).resolve() for path in images]
    if not schema_path.is_file() or any(not path.is_file() for path in image_paths):
        raise ReasoningError("Schema or attached media file is missing")
    arguments = ["exec", "--ephemeral", "--json", "--model", model,
                 "--sandbox", "read-only", "--output-schema", str(schema_path)]
    for path in image_paths:
        arguments.extend(("--image", str(path)))
    arguments.extend(("--", "-"))
    if os.name == "nt" and executable.lower().endswith((".cmd", ".bat")):
        node = shutil.which("node.exe") or shutil.which("node")
        script = Path(executable).resolve().parent / "node_modules/@openai/codex/bin/codex.js"
        if not node or not script.is_file():
            raise ReasoningError("Codex CLI JavaScript entry point or Node.js runtime is unavailable")
        invocation = [node, str(script), *arguments]
    else:
        invocation = [executable, *arguments]
    try:
        completed = subprocess.run(invocation, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", input=prompt,
                                   timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise ReasoningError(f"Codex call timed out after {timeout}s") from exc
    events = []
    for line in (completed.stdout or "").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    messages = [event["item"]["text"] for event in events
                if event.get("type") == "item.completed"
                and event.get("item", {}).get("type") == "agent_message"]
    usage = next((event.get("usage", {}) for event in reversed(events)
                  if event.get("type") == "turn.completed"), {})
    if completed.returncode or not messages:
        error = (completed.stderr or completed.stdout).strip().splitlines()[-1:] or ["No structured response"]
        raise ReasoningError(f"Codex CLI failed ({completed.returncode}): {error[0][:300]}")
    try:
        result = json.loads(messages[-1])
    except json.JSONDecodeError as exc:
        raise ReasoningError("Codex returned a final response that was not JSON") from exc
    return result, {"model": model, "input_tokens": usage.get("input_tokens", 0),
                    "output_tokens": usage.get("output_tokens", 0), "calls": 1}
