#!/usr/bin/env python3
"""NexFlow Engineering Audit Report Generator — CLI entry point.

Usage:
    # Full batch from Rishi's CSV
    python generate_audit.py --csv nexflow_outreach_ready.csv --workers 5

    # Single org (for testing)
    python generate_audit.py --org supabase --name "Supabase Inc."

    # Subset of CSV
    python generate_audit.py --csv nexflow_outreach_ready.csv --limit 5

    # Single company from CSV
    python generate_audit.py --csv nexflow_outreach_ready.csv --company "Segment"

    # Retry failures
    python generate_audit.py --csv nexflow_outreach_ready.csv --retry-failed

    # Dry run
    python generate_audit.py --csv nexflow_outreach_ready.csv --dry-run

    # Utilities
    python generate_audit.py --clear-cache segmentio
    python generate_audit.py --rate-limit-status
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

from config import GITHUB_TOKENS, ANTHROPIC_API_KEY, DEFAULT_WORKERS


console = Console()


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
    )


def validate_env():
    """Check required environment variables are set."""
    errors = []
    if not GITHUB_TOKENS:
        errors.append("GITHUB_TOKENS not set. Add comma-separated GitHub PATs to .env")
    if not ANTHROPIC_API_KEY:
        errors.append("ANTHROPIC_API_KEY not set. Add your Anthropic API key to .env")
    if errors:
        console.print("\n[bold red]Configuration Error[/bold red]\n")
        for e in errors:
            console.print(f"  [red]✗[/red] {e}")
        console.print("\n  Copy .env.example to .env and fill in your keys.\n")
        sys.exit(1)
    console.print(f"  [green]✓[/green] {len(GITHUB_TOKENS)} GitHub token(s) loaded ({len(GITHUB_TOKENS) * 5000} req/hr)")
    console.print(f"  [green]✓[/green] Anthropic API key loaded")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="generate_audit",
        description="NexFlow Engineering Audit Report Generator",
    )

    # Input modes (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument(
        "--csv", type=str, help="Path to Rishi's outreach CSV file"
    )
    input_group.add_argument(
        "--org", type=str, help="Single GitHub org to audit (e.g., supabase)"
    )

    # Filtering
    parser.add_argument(
        "--name", type=str, help="Company name (used with --org)", default=None
    )
    parser.add_argument(
        "--company", type=str, help="Filter CSV to a single company name"
    )
    parser.add_argument(
        "--limit", type=int, help="Process only the first N rows from CSV"
    )

    # Batch control
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of concurrent workers (default: {DEFAULT_WORKERS})",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Only re-process orgs that failed in the last batch",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be processed without making API calls",
    )

    # Utilities
    parser.add_argument(
        "--clear-cache",
        type=str,
        nargs="?",
        const="__all__",
        metavar="ORG",
        help="Clear cache for an org (or all if no org specified)",
    )
    parser.add_argument(
        "--rate-limit-status",
        action="store_true",
        help="Check current GitHub API rate limit status for all tokens",
    )

    # Misc
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable debug logging"
    )

    return parser


async def check_rate_limits():
    """Check and display rate limit status for all configured tokens."""
    import aiohttp

    console.print("\n[bold blue]GitHub API Rate Limit Status[/bold blue]\n")
    for i, token in enumerate(GITHUB_TOKENS, 1):
        try:
            async with aiohttp.ClientSession() as session:
                headers = {
                    "Authorization": f"token {token}",
                    "Accept": "application/vnd.github.v3+json",
                }
                async with session.get(
                    "https://api.github.com/rate_limit", headers=headers
                ) as resp:
                    data = await resp.json()
                    core = data["resources"]["core"]
                    remaining = core["remaining"]
                    limit = core["limit"]
                    pct = remaining / limit * 100 if limit else 0
                    color = "green" if pct > 50 else "yellow" if pct > 20 else "red"
                    console.print(
                        f"  Token {i}: [{color}]{remaining}/{limit}[/{color}] "
                        f"({pct:.0f}% remaining)"
                    )
        except Exception as e:
            console.print(f"  Token {i}: [red]Error — {e}[/red]")


def clear_cache(org: str | None):
    """Clear cached API responses."""
    from cache.manager import CacheManager

    mgr = CacheManager()
    if org == "__all__":
        mgr.clear()
        console.print("[green]All cache cleared.[/green]")
    else:
        mgr.clear(org)
        console.print(f"[green]Cache cleared for {org}.[/green]")


async def run_batch(args):
    """Run the main audit generation pipeline."""
    from batch.runner import BatchRunner

    runner = BatchRunner(
        csv_path=args.csv,
        org=args.org,
        company_name=args.name,
        workers=args.workers,
        limit=args.limit,
        company_filter=args.company,
        retry_failed=args.retry_failed,
        dry_run=args.dry_run,
    )
    summary = await runner.run()
    return summary


def main():
    parser = build_parser()
    args = parser.parse_args()

    setup_logging(args.verbose)

    # Handle utility commands first
    if args.rate_limit_status:
        if not GITHUB_TOKENS:
            console.print("[red]No GitHub tokens configured.[/red]")
            sys.exit(1)
        asyncio.run(check_rate_limits())
        return

    if args.clear_cache is not None:
        org = None if args.clear_cache == "__all__" else args.clear_cache
        clear_cache(org)
        return

    # Validate we have an input mode
    if not args.csv and not args.org:
        parser.print_help()
        console.print("\n[yellow]Provide --csv or --org to generate reports.[/yellow]")
        sys.exit(1)

    # Validate CSV exists
    if args.csv and not Path(args.csv).exists():
        console.print(f"[red]CSV file not found: {args.csv}[/red]")
        sys.exit(1)

    console.print("\n[bold blue]NexFlow Engineering Audit Generator[/bold blue]")
    console.print("=" * 45)

    # Validate environment (skip for dry runs)
    if not args.dry_run:
        validate_env()

    # Run the batch
    summary = asyncio.run(run_batch(args))

    if summary.get("dry_run"):
        return

    # Final status
    if summary.get("failed_count", 0) > 0:
        console.print(
            f"\n[yellow]Run with --retry-failed to reprocess "
            f"{summary['failed_count']} failed orgs.[/yellow]"
        )

    console.print("\n[bold green]Done.[/bold green]\n")


if __name__ == "__main__":
    main()
