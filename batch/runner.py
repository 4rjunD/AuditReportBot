import asyncio
import json
import time
import logging
import os
import tempfile
import shutil

from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeRemainingColumn, MofNCompleteColumn
from rich.console import Console

from config import DEFAULT_WORKERS, OUTPUT_DIR
from collectors.csv_loader import load_csv, filter_rows, identify_gaps
from collectors.github_deep import GitHubDeepCollector
from collectors.normalizer import normalize, normalize_partial
from analysis.metrics import compute_all
from analysis.scoring import compute_health_score
from analysis.insights import generate_findings, generate_narrative, generate_narrative_fallback
from charts.renderer import render_all_charts
from output.pdf_builder import build_report
from cache.manager import CacheManager


class BatchRunner:
    def __init__(self, csv_path: str | None = None, org: str | None = None,
                 company_name: str | None = None, workers: int = DEFAULT_WORKERS,
                 limit: int | None = None, company_filter: str | None = None,
                 retry_failed: bool = False, dry_run: bool = False):
        self.csv_path = csv_path
        self.org = org
        self.company_name = company_name
        self.workers = workers
        self.limit = limit
        self.company_filter = company_filter
        self.retry_failed = retry_failed
        self.dry_run = dry_run
        self.console = Console()
        self.results = {"success": [], "failed": [], "partial": []}
        self.start_time = None

    async def run(self) -> dict:
        """Main entry point. Returns batch summary dict."""
        self.start_time = time.time()

        # Build the list of orgs to process
        if self.org:
            # Single org mode
            rows = [{"company_name": self.company_name or self.org, "github_org": self.org}]
        elif self.csv_path:
            rows = load_csv(self.csv_path)
            rows = filter_rows(rows, company=self.company_filter, limit=self.limit)
            if self.retry_failed:
                rows = self._filter_to_failed(rows)
        else:
            raise ValueError("Must provide --csv or --org")

        if self.dry_run:
            return self._dry_run_report(rows)

        self.console.print(f"\n[bold blue]NexFlow Audit Generator[/bold blue]")
        self.console.print(f"Processing {len(rows)} organizations with {self.workers} workers\n")

        # Initialize shared resources
        from config import GITHUB_TOKENS
        cache_mgr = CacheManager()
        collector = GitHubDeepCollector(GITHUB_TOKENS, cache_mgr)

        # Create output directory
        from datetime import date
        date_str = date.today().isoformat()
        output_dir = OUTPUT_DIR / date_str
        output_dir.mkdir(parents=True, exist_ok=True)

        # Process with semaphore for concurrency control
        semaphore = asyncio.Semaphore(self.workers)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeRemainingColumn(),
            console=self.console
        ) as progress:
            task = progress.add_task("Generating reports...", total=len(rows))

            async def process_with_semaphore(row):
                async with semaphore:
                    progress.update(task, description=f"Processing {row['company_name']}...")
                    result = await self._process_single(row, collector, output_dir, date_str)
                    progress.advance(task)
                    return result

            tasks = [process_with_semaphore(row) for row in rows]
            await asyncio.gather(*tasks)

        # Write batch summary
        summary = self._build_summary(rows, date_str, output_dir)
        summary_path = output_dir / "_batch_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        self._print_summary(summary)
        return summary

    async def _process_single(self, row: dict, collector: GitHubDeepCollector,
                               output_dir, date_str: str) -> dict:
        """Process a single organization end-to-end."""
        org = row["github_org"]
        company = row["company_name"]

        try:
            # Step 1: Fetch deep data
            deep_data = await collector.fetch_all(org)

            # Step 2: Normalize (merge CSV + API data)
            if deep_data and any(deep_data.get(k) for k in ["repos", "pulls", "commits"]):
                data = normalize(row, deep_data)
            else:
                data = normalize_partial(row)

            # Step 3: Compute metrics
            all_metrics = compute_all(data)

            # Flatten metrics for chart rendering and insights
            flat_metrics = {}
            for category_metrics in all_metrics.values():
                if isinstance(category_metrics, dict):
                    flat_metrics.update(category_metrics)

            # Step 4: Score
            health_score, score_breakdown = compute_health_score(all_metrics)

            # Step 5: Generate findings
            findings = generate_findings(flat_metrics, score_breakdown, data)

            # Step 6: Generate narrative via Claude
            try:
                narrative = await generate_narrative(company, data, flat_metrics, health_score, findings)
            except Exception as e:
                logging.warning(f"Claude API failed for {company}: {e}. Using fallback.")
                narrative = generate_narrative_fallback(company, data, flat_metrics, health_score, findings)

            # Step 7: Render charts
            chart_dir = tempfile.mkdtemp(prefix=f"nexflow_{org}_")
            charts = render_all_charts(flat_metrics, chart_dir)

            # Step 8: Build PDF
            safe_name = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in company)
            pdf_path = str(output_dir / f"{safe_name}_Engineering_Audit.pdf")
            build_report(pdf_path, company, data, all_metrics, health_score,
                        score_breakdown, narrative, charts, date_str)

            # Cleanup chart temp dir
            shutil.rmtree(chart_dir, ignore_errors=True)

            status = "partial" if not data.get("deep_data_available") else "success"
            self.results[status].append(company)
            return {"company": company, "org": org, "status": status, "pdf": pdf_path}

        except Exception as e:
            logging.error(f"Failed to process {company} ({org}): {e}", exc_info=True)
            self.results["failed"].append({"company": company, "org": org, "error": str(e)})
            return {"company": company, "org": org, "status": "failed", "error": str(e)}

    def _filter_to_failed(self, rows: list[dict]) -> list[dict]:
        """Filter rows to only previously failed orgs."""
        # Look for the most recent _batch_summary.json
        import glob
        summaries = sorted(glob.glob(str(OUTPUT_DIR / "*" / "_batch_summary.json")))
        if not summaries:
            self.console.print("[yellow]No previous batch summary found. Processing all.[/yellow]")
            return rows
        with open(summaries[-1]) as f:
            prev = json.load(f)
        failed_orgs = {item["org"] if isinstance(item, dict) else item for item in prev.get("failed", [])}
        filtered = [r for r in rows if r["github_org"] in failed_orgs]
        self.console.print(f"[yellow]Retrying {len(filtered)} previously failed orgs[/yellow]")
        return filtered

    def _dry_run_report(self, rows: list[dict]) -> dict:
        """Print what would happen without making API calls."""
        self.console.print(f"\n[bold yellow]DRY RUN[/bold yellow] — no API calls will be made\n")
        for i, row in enumerate(rows, 1):
            gaps = identify_gaps(row)
            gap_str = f" (missing: {', '.join(gaps)})" if gaps else ""
            self.console.print(f"  {i}. {row['company_name']} ({row['github_org']}){gap_str}")
        self.console.print(f"\n  Total: {len(rows)} organizations")
        est_calls = len(rows) * 35  # rough estimate
        self.console.print(f"  Estimated API calls: ~{est_calls}")
        self.console.print(f"  Estimated time: ~{len(rows) * 60 // self.workers // 60} minutes")
        return {"dry_run": True, "count": len(rows)}

    def _build_summary(self, rows, date_str, output_dir) -> dict:
        elapsed = time.time() - self.start_time
        return {
            "date": date_str,
            "total": len(rows),
            "success": len(self.results["success"]),
            "partial": len(self.results["partial"]),
            "failed_count": len(self.results["failed"]),
            "failed": self.results["failed"],
            "success_list": self.results["success"],
            "partial_list": self.results["partial"],
            "total_time_seconds": round(elapsed, 1),
            "avg_time_per_report": round(elapsed / max(len(rows), 1), 1),
            "output_dir": str(output_dir),
        }

    def _print_summary(self, summary: dict):
        self.console.print(f"\n[bold green]Batch Complete[/bold green]")
        self.console.print(f"  Success: {summary['success']}")
        self.console.print(f"  Partial: {summary['partial']}")
        self.console.print(f"  Failed:  {summary['failed_count']}")
        self.console.print(f"  Time:    {summary['total_time_seconds']:.0f}s ({summary['avg_time_per_report']:.1f}s avg)")
        self.console.print(f"  Output:  {summary['output_dir']}")
        if summary['failed']:
            self.console.print(f"\n[bold red]Failed organizations:[/bold red]")
            for f in summary['failed']:
                name = f['company'] if isinstance(f, dict) else f
                err = f.get('error', 'unknown') if isinstance(f, dict) else ''
                self.console.print(f"    - {name}: {err}")
