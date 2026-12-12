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
  frontier_baseline_model: "gpt-4o"

tiers:
  0:
    model: "gpt-4o-mini"
    base_url: "https://api.openai.com/v1/chat/completions"
    api_key_env: "OPENAI_API_KEY"
  1:
    model: "gpt-4.1-mini"
    base_url: "https://api.openai.com/v1/chat/completions"
    api_key_env: "OPENAI_API_KEY"
  2:
    model: "gpt-4o"
    base_url: "https://api.openai.com/v1/chat/completions"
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


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="vayu-router",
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


if __name__ == "__main__":
    main()
