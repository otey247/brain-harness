"""``brain`` command line.

brain ask "What did we decide about retrieval?"
brain tools grep "grep first"          # run one primitive, no model
brain index build                      # (re)build the optional local index
brain mcp [--transport streamable-http]
brain serve [--port 8000]
brain eval [--golden evals/golden/example.yaml]
brain models                           # which model each role uses, and any missing key
brain smoke [--model claude:<id> --model openai:<id>]  # one live question per model, with tokens and cost
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from brain_harness.config import load_settings


def _harness(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from brain_harness.agent.loop import Harness

    settings = load_settings(args.config)
    index = settings.scratch_dir.parent / "index.sqlite" if args.index else None
    return Harness(settings, bundle_name=args.bundle, index_path=index)


def cmd_ask(args: argparse.Namespace) -> int:
    from brain_harness.observability.tracing import setup_tracing

    setup_tracing()
    result = _harness(args).ask_sync(args.question)
    if args.json:
        print(result.answer.model_dump_json(indent=2))
        return 0
    a = result.answer
    print(a.answer)
    for c in a.citations:
        print(f"  [{c.path}:{c.start_line}-{c.end_line}] {c.quote}")
    for g in a.gaps:
        print(f"  gap: {g}")
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    from brain_harness.tools.knowledge import ToolError

    tools = _harness(args).tools()
    kwargs = json.loads(args.kwargs) if args.kwargs else {}
    if args.arg is not None:
        first = {
            "grep": "pattern",
            "read": "path",
            "list": "directory",
            "glob": "pattern",
            "links": "path",
            "search": "query",
        }.get(args.name)
        if first:
            kwargs[first] = args.arg
    try:
        print(getattr(tools, args.name)(**kwargs))
    except ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    h = _harness(argparse.Namespace(**{**vars(args), "index": True}))
    count = h.index.rebuild(h.bundle)
    print(f"indexed {count} concepts at commit {h.index.indexed_commit or 'unknown'}")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from brain_harness.apps.mcp_server import build_server
    from brain_harness.observability.tracing import setup_tracing

    setup_tracing()
    build_server(_harness(args)).run(transport=args.transport)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from brain_harness.apps.api import create_app

    uvicorn.run(create_app(_harness(args)), host=args.host, port=args.port)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path.cwd()))
    from evals.runner import run_golden

    summary = run_golden(_harness(args), Path(args.golden), Path(args.out))
    print(json.dumps(summary, indent=2))
    return 0 if summary.get("gates_passed", False) else 2


SMOKE_QUESTION = "What did we decide about retrieval, and why?"


def cmd_models(args: argparse.Namespace) -> int:
    from brain_harness.config import ROLE_NAMES
    from brain_harness.models.registry import missing_key, model_settings, normalize, role_model

    settings = load_settings(args.config)
    if settings.roles is None:
        print("no models configured: add config/roles.yaml or set BRAIN_MODEL", file=sys.stderr)
        return 1
    missing: dict[str, str] = {}
    for role in ROLE_NAMES:
        chosen = role_model(settings, role)
        chain = [normalize(m) for m in [chosen.model, *chosen.fallbacks]]
        cache = model_settings(settings, role).get("anthropic_cache_instructions")
        line = f"{role:<9} {' -> '.join(chain)}"
        if cache:
            line += f"  (prompt cache {cache})"
        print(line)
        for model in chain:
            if key := missing_key(model):
                missing.setdefault(key, model)
    for key, model in missing.items():
        print(f"{key} is not set (needed for {model})", file=sys.stderr)
    return 1 if missing else 0


def _cost_text(usage: dict[str, Any]) -> str:
    unpriced = int(usage.get("unpriced_responses") or 0)
    if unpriced and not usage.get("cost_usd"):
        return "cost unknown (no price listed for this model)"
    text = f"cost ${usage.get('cost_usd', 0):.4f}"
    return f"{text} (+{unpriced} unpriced responses)" if unpriced else text


def _smoke_one(args: argparse.Namespace) -> tuple[bool, dict[str, Any]]:
    result = _harness(args).ask_sync(args.question)
    a, usage = result.answer, result.record.usage
    print()
    print(a.answer)
    for c in a.citations:
        print(f"  [{c.path}:{c.start_line}-{c.end_line}] {c.quote}")
    for g in a.gaps:
        print(f"  gap: {g}")
    print()
    print(
        f"requests {usage.get('requests')}  tool calls {usage.get('tool_calls')}  "
        f"input {usage.get('input_tokens')}  output {usage.get('output_tokens')}  "
        f"cache read {usage.get('cache_read_tokens')}  cache write {usage.get('cache_write_tokens')}  "
        f"{_cost_text(usage)}  {result.record.duration_s}s"
    )
    grounded = bool(a.citations) and not a.abstained and result.citations.validity == 1.0
    print("smoke: PASS" if grounded else "smoke: FAIL (no verified citations, or a citation failed the check)")
    return grounded, dict(usage)


def cmd_smoke(args: argparse.Namespace) -> int:
    """One real question per model against the example bundle.

    ``--model`` can be given more than once to test several providers in one sitting
    (for example a Claude model and an OpenAI model). Every model's API key is checked
    before anything is sent, so a missing key costs nothing. Exits 0 only if every
    model gives a grounded answer, 1 for a missing key or no models, 3 otherwise.
    """
    import os

    from brain_harness.config import ROLE_NAMES
    from brain_harness.models.registry import missing_key, normalize

    models: list[str] = args.model or []
    if not models:
        if cmd_models(args):
            return 1
        try:
            return 0 if _smoke_one(args)[0] else 3
        except Exception as exc:
            print(f"smoke: ERROR {type(exc).__name__}: {exc}")
            return 3

    missing = {k: m for m in models if (k := missing_key(m))}
    for key, model in missing.items():
        print(f"{key} is not set (needed for {normalize(model)}); nothing was run", file=sys.stderr)
    if missing:
        return 1

    # --model means "every role uses this model", so per-role overrides would hide what is being tested.
    for role in ROLE_NAMES:
        os.environ.pop(f"BRAIN_{role.upper()}_MODEL", None)

    results: list[tuple[str, str, dict[str, Any]]] = []
    for model in models:
        os.environ["BRAIN_MODEL"] = model
        print(f"\n=== {normalize(model)} ===")
        if cmd_models(args):
            results.append((model, "FAIL", {}))
            continue
        try:
            passed, usage = _smoke_one(args)
            results.append((model, "PASS" if passed else "FAIL", usage))
        except Exception as exc:  # one provider failing should not stop the next
            print(f"smoke: ERROR {type(exc).__name__}: {exc}")
            results.append((model, "ERROR", {}))

    if len(models) > 1:
        print("\nsummary")
        for model, verdict, usage in results:
            line = f"  {verdict:<5} {normalize(model)}"
            if usage:
                line += (
                    f"  input {usage.get('input_tokens')}  output {usage.get('output_tokens')}  "
                    f"cache read {usage.get('cache_read_tokens')}  {_cost_text(usage)}"
                )
            print(line)
        total = sum(float(u.get("cost_usd") or 0) for _, _, u in results)
        print(f"  total cost ${total:.4f}")
    return 0 if all(v == "PASS" for _, v, _ in results) else 3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brain", description="Agentic search over OKF bundles")
    parser.add_argument("--config", default=None, help="config directory (default: ./config or BRAIN_CONFIG_DIR)")
    parser.add_argument("--bundle", default=None, help="bundle name from bundles.yaml")
    parser.add_argument("--index", action="store_true", help="attach the local index and enable search")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ask", help="answer a question with citations")
    p.add_argument("question")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("tools", help="run one read tool without a model")
    p.add_argument("name", choices=["list", "glob", "grep", "read", "frontmatter_query", "links", "search"])
    p.add_argument("arg", nargs="?")
    p.add_argument("--kwargs", help="extra arguments as JSON")
    p.set_defaults(func=cmd_tools)

    p = sub.add_parser("index", help="build the local FTS index")
    p.add_argument("action", choices=["build"])
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("mcp", help="run the MCP server")
    p.add_argument("--transport", default="stdio", choices=["stdio", "sse", "streamable-http"])
    p.set_defaults(func=cmd_mcp)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("eval", help="run the golden set")
    p.add_argument("--golden", default="evals/golden/example.yaml")
    p.add_argument("--out", default=".brain/evals")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("models", help="show each role's model and any missing API key")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("smoke", help="ask one real question end to end and report tokens and cost")
    p.add_argument(
        "--model",
        action="append",
        help="use this model for every role, e.g. claude:<model id>; repeat it to test several models in turn",
    )
    p.add_argument("--question", default=SMOKE_QUESTION)
    p.set_defaults(func=cmd_smoke)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
