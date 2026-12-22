"""CLI entrypoint for Vayu AI Router: init, serve, report."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


_EXAMPLE_CONFIG = "vayu_config.example.yaml"


def _cmd_init(args: argparse.Namespace) -> None:
    """Generate a starter vayu_config.yaml in the current directory."""
    dest = Path.cwd() / "vayu_config.yaml"
    if dest.exists() and not args.force:
        print(f"\u26a0\ufe0f  {dest} already exists.  Use --force to overwrite.")
        sys.exit(1)

    # Look for the example config shipped alongside this package
    example = Path(__file__).resolve().parent.parent / _EXAMPLE_CONFIG
    if not example.exists():
        # Fallback: generate inline
        example = None

    if example:
        shutil.copy(example, dest)
    else:
        # Inline minimal config
        dest.write_text(
            """\
router:
  repo_id: "AkshaXA/vayu-ai-router-v1"
  frontier_risk_threshold: 0.30
  slm_confidence_threshold: 0.55
  guardrail_threshold: 0.90
  guardrail_mode: "block"

telemetry:
  db_path: "vayu_telemetry.db"
  frontier_baseline_model: "claude-opus-5.5"

tiers:
  0:
    model: "gpt-6-luna"
    base_url: "https://api.openai.com/v1/chat/completions"
    api_key_env: "OPENAI_API_KEY"
  1:
    model: "gpt-6.2-sol"
    base_url: "https://api.openai.com/v1/chat/completions"
    api_key_env: "OPENAI_API_KEY"
  2:
    model: "claude-opus-5.5"
    base_url: "https://api.openai.com/v1/chat/completions"  # Or your OpenAI-compatible gateway URL
    api_key_env: "OPENAI_API_KEY"

pricing:
  sync_url: "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"
  cache_path: "~/.cache/vayu_router/model_prices.json"
  offline_mode: false
  overrides: {}
""",
            encoding="utf-8",
        )
    print(f"\u2705 Created {dest}")


def _cmd_serve(args: argparse.Namespace) -> None:
    """Start the Vayu AI Router FastAPI gateway."""
    import uvicorn

    from vayu_router.proxy import create_app

    app = create_app(config_path=args.config)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def _cmd_report(args: argparse.Namespace) -> None:
    """Print an ROI report from the telemetry database."""
    from rich.console import Console
    from rich.table import Table

    from vayu_router.telemetry import generate_roi_report

    report = generate_roi_report(args.db, days=args.days)
    console = Console()

    if report.total_requests == 0:
        console.print(f"[yellow]No telemetry data found in {args.db} for the last {args.days} day(s).[/]")
        return

    console.print(f"\n[bold cyan]Vayu AI Router ROI Report \u2014 Last {report.days} day(s)[/]\n")

    summary = Table(title="Summary", show_header=False, border_style="cyan")
    summary.add_column("Metric", style="bold")
    summary.add_column("Value", justify="right")
    summary.add_row("Total Requests", str(report.total_requests))
    summary.add_row("Blocked Injections", str(report.blocked_injections))
    summary.add_row("Fail-Safe Escalations", str(report.failsafe_escalations))
    summary.add_row("p50 Latency", f"{report.p50_latency_ms:.2f} ms")
    summary.add_row("p95 Latency", f"{report.p95_latency_ms:.2f} ms")
    summary.add_row("p99 Latency", f"{report.p99_latency_ms:.2f} ms")
    summary.add_row("Actual Spend", f"${report.actual_spend_usd:.6f}")
    summary.add_row("All-Frontier Counterfactual", f"${report.counterfactual_spend_usd:.6f}")
    summary.add_row("Net Savings", f"${report.net_savings_usd:.6f} ({report.net_savings_pct:.1f}%)")
    summary.add_row("UNPRICED Requests", str(report.unpriced_requests))
    console.print(summary)

    if report.tier_breakdown:
        tier_tbl = Table(title="Breakdown by Tier", border_style="green")
        tier_tbl.add_column("Tier")
        tier_tbl.add_column("Requests", justify="right")
        tier_tbl.add_column("Actual ($)", justify="right")
        tier_tbl.add_column("Counterfactual ($)", justify="right")
        for tier_name, data in sorted(report.tier_breakdown.items()):
            tier_tbl.add_row(
                tier_name,
                str(data["requests"]),
                f"{data['actual_cost_usd']:.6f}",
                f"{data['counterfactual_cost_usd']:.6f}",
            )
        console.print(tier_tbl)

    if report.tool_breakdown:
        tool_tbl = Table(title="Breakdown by Tool/Intent", border_style="magenta")
        tool_tbl.add_column("Tool")
        tool_tbl.add_column("Requests", justify="right")
        tool_tbl.add_column("Actual ($)", justify="right")
        tool_tbl.add_column("Counterfactual ($)", justify="right")
        for tool_name, data in sorted(report.tool_breakdown.items()):
            tool_tbl.add_row(
                tool_name,
                str(data["requests"]),
                f"{data['actual_cost_usd']:.6f}",
                f"{data['counterfactual_cost_usd']:.6f}",
            )
        console.print(tool_tbl)

    console.print()


def _cmd_audit(args: argparse.Namespace) -> None:
    """Run offline ROI & security audit on a JSONL or JSONL.GZ log file."""
    import json

    from rich.console import Console

    from vayu_router.audit import render_audit_markdown, render_audit_report, run_audit
    from vayu_router.config import TierConfig, load_config

    cfg = load_config(args.config)
    if args.mode is not None:
        cfg.long_context.mode = args.mode
    if args.guardrail_threshold is not None:
        cfg.router.guardrail_threshold = float(args.guardrail_threshold)
        cfg.long_context.guardrail_threshold = float(args.guardrail_threshold)
    if args.guardrail_mode is not None:
        cfg.router.guardrail_mode = args.guardrail_mode
    if args.slm_model is not None:
        tier0 = cfg.tiers.get(0, TierConfig())
        cfg.tiers[0] = TierConfig(model=args.slm_model, base_url=tier0.base_url, api_key_env=tier0.api_key_env)
    if args.mid_model is not None:
        tier1 = cfg.tiers.get(1, TierConfig())
        cfg.tiers[1] = TierConfig(model=args.mid_model, base_url=tier1.base_url, api_key_env=tier1.api_key_env)
    if args.frontier_model is not None:
        tier2 = cfg.tiers.get(2, TierConfig())
        cfg.tiers[2] = TierConfig(model=args.frontier_model, base_url=tier2.base_url, api_key_env=tier2.api_key_env)

    report = run_audit(
        args.input,
        config=cfg,
        cost_map_path=args.cost_map,
        baseline_model=args.baseline_model,
        include_samples=args.include_samples,
        days_override=args.days,
    )
    render_audit_report(report, console=Console())

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report.to_dict(), fh, indent=2)

    if args.markdown_out:
        md_path = Path(args.markdown_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_audit_markdown(report), encoding="utf-8")

    if args.fail_on_injection and (report.blocked_requests > 0 or report.flagged_requests > 0):
        sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="vayu",
        description="Vayu AI Router \u2014 Sub-6ms LLM routing gateway with prompt-injection defense.",
    )
    sub = parser.add_subparsers(dest="command")

    # init
    p_init = sub.add_parser("init", help="Generate a starter vayu_config.yaml")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config")

    # serve
    p_serve = sub.add_parser("serve", help="Start the Vayu AI Router gateway")
    p_serve.add_argument("--config", default="vayu_config.yaml", help="Path to config YAML")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")

    # report
    p_report = sub.add_parser("report", help="Print an ROI report")
    p_report.add_argument("--days", type=int, default=7, help="Number of days to report on")
    p_report.add_argument(
        "--db",
        default=os.environ.get("VAYU_DB_PATH", "vayu_telemetry.db"),
        help="Path to telemetry DB",
    )

    # audit
    p_audit = sub.add_parser("audit", help="Run offline ROI & security audit on JSONL(.gz) logs")
    p_audit.add_argument("input", help="Path to input .jsonl, .jsonl.gz, .json, .json.gz, or .txt log file")
    p_audit.add_argument("--config", default=None, help="Path to vayu_config.yaml")
    p_audit.add_argument("--cost-map", default=None, help="Path to LiteLLM JSON pricing map")
    p_audit.add_argument("--baseline-model", default=None, help="Fallback baseline model name for plain-text logs or rows missing model")
    p_audit.add_argument("--slm-model", default=None, help="Override Tier 0 (SLM) model name for cost simulation")
    p_audit.add_argument("--mid-model", default=None, help="Override Tier 1 (Mid) model name for cost simulation")
    p_audit.add_argument("--frontier-model", default=None, help="Override Tier 2 (Frontier) model name for cost simulation")
    p_audit.add_argument("--mode", choices=["deep_scan", "head_tail"], default=None, help="Long-context mode override")
    p_audit.add_argument("--guardrail-threshold", type=float, default=None, help="Guardrail threshold override")
    p_audit.add_argument("--guardrail-mode", choices=["block", "flag"], default=None, help="Guardrail mode override")
    p_audit.add_argument("--output", default=None, help="Path to write JSON audit report")
    p_audit.add_argument("--markdown-out", default=None, help="Path to write Markdown ROI report")
    p_audit.add_argument("--include-samples", action="store_true", help="Include truncated prompt excerpts in JSON report")
    p_audit.add_argument("--fail-on-injection", action="store_true", help="Exit with code 2 if injections are detected")
    p_audit.add_argument("--days", type=float, default=None, help="Override time span in days for 30-day projection")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    if args.command == "init":
        _cmd_init(args)
    elif args.command == "serve":
        _cmd_serve(args)
    elif args.command == "report":
        _cmd_report(args)
    elif args.command == "audit":
        _cmd_audit(args)


if __name__ == "__main__":
    main()
