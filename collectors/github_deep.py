"""Async GitHub API client for deep data fetching with token rotation,
rate limiting, conditional requests, and exponential backoff."""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from itertools import cycle

import aiohttp

from config import (
    GITHUB_API_BASE,
    GITHUB_BACKOFF_BASE,
    GITHUB_MAX_CONCURRENT,
    GITHUB_MAX_RETRIES,
    GITHUB_TOKENS,
)

logger = logging.getLogger(__name__)


class GitHubDeepCollector:
    """Fetches detailed GitHub data for an organisation's repositories.

    Features
    --------
    * Round-robin PAT rotation across every request.
    * ``asyncio.Semaphore`` to cap concurrency at *GITHUB_MAX_CONCURRENT*.
    * Exponential back-off (1 s, 2 s, 4 s, 8 s, 16 s) on 403 / 429.
    * Conditional requests via ``If-None-Match`` / ``ETag`` headers.
    * Automatic pagination following GitHub ``Link`` headers.
    * Special handling for the 202 "stats computing" response.
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, tokens: list[str], cache_manager) -> None:
        if not tokens:
            raise ValueError(
                "At least one GitHub PAT is required. "
                "Set the GITHUB_TOKENS environment variable."
            )
        self._tokens = tokens
        self._token_cycle = cycle(tokens)
        self._cache = cache_manager
        self._semaphore = asyncio.Semaphore(GITHUB_MAX_CONCURRENT)
        self._session: aiohttp.ClientSession | None = None

    # ------------------------------------------------------------------
    # Session helpers
    # ------------------------------------------------------------------

    async def _ensure_session(self) -> aiohttp.ClientSession:
        """Lazily create (or return existing) ``aiohttp.ClientSession``."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={"Accept": "application/vnd.github+json"},
            )
        return self._session

    async def close(self) -> None:
        """Close the underlying HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # Token rotation
    # ------------------------------------------------------------------

    def _next_token(self) -> str:
        """Return the next PAT in the round-robin cycle."""
        return next(self._token_cycle)

    # ------------------------------------------------------------------
    # Pagination helper
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_next_link(link_header: str | None) -> str | None:
        """Extract the ``next`` URL from a GitHub ``Link`` header."""
        if not link_header:
            return None
        for part in link_header.split(","):
            segment = part.strip()
            if 'rel="next"' in segment:
                url = segment.split(";")[0].strip().strip("<>")
                return url
        return None

    # ------------------------------------------------------------------
    # Core request method
    # ------------------------------------------------------------------

    async def _request(self, endpoint: str, org: str) -> dict | list:
        """Make an API request with caching, token rotation, rate limiting,
        pagination, and exponential back-off.

        Parameters
        ----------
        endpoint:
            Full API path, e.g. ``/orgs/acme/repos``.
        org:
            Organisation slug — used as part of the cache key.

        Returns
        -------
        Parsed JSON (``dict`` or ``list``).
        """
        # ---- check cache ------------------------------------------------
        cached_data, cached_etag = self._cache.get(org, endpoint)
        if cached_data is not None:
            logger.debug("Cache hit for %s:%s", org, endpoint)
            return cached_data

        # ---- prepare request --------------------------------------------
        session = await self._ensure_session()
        url: str = endpoint if endpoint.startswith("http") else f"{GITHUB_API_BASE}{endpoint}"
        all_items: list = []
        is_list_endpoint = True  # assume list; adjusted after first response
        etag: str | None = None

        while url:
            token = self._next_token()
            headers = {"Authorization": f"token {token}"}

            if cached_etag is not None and not all_items:
                headers["If-None-Match"] = cached_etag

            response_data = None

            for attempt in range(GITHUB_MAX_RETRIES):
                async with self._semaphore:
                    try:
                        async with session.get(url, headers=headers) as resp:
                            # -- 304 Not Modified: return cached data -----
                            if resp.status == 304:
                                logger.debug("304 Not Modified for %s", endpoint)
                                cached_data_304, _ = self._cache.get(org, endpoint)
                                if cached_data_304 is not None:
                                    return cached_data_304
                                # ETag present but no cached body — fall through
                                break

                            # -- 404: resource does not exist -------------
                            if resp.status == 404:
                                logger.warning("404 Not Found: %s", url)
                                return [] if is_list_endpoint else {}

                            # -- 403 / 429: rate limited — back off -------
                            if resp.status in (403, 429):
                                wait = GITHUB_BACKOFF_BASE * (2 ** attempt)
                                logger.warning(
                                    "Rate-limited (%s) on %s — retrying in %ss "
                                    "(attempt %d/%d)",
                                    resp.status,
                                    url,
                                    wait,
                                    attempt + 1,
                                    GITHUB_MAX_RETRIES,
                                )
                                await asyncio.sleep(wait)
                                # Rotate to a fresh token for the retry
                                token = self._next_token()
                                headers["Authorization"] = f"token {token}"
                                continue

                            resp.raise_for_status()

                            # -- Capture ETag -----------------------------
                            etag = resp.headers.get("ETag")

                            response_data = await resp.json()

                            # -- Pagination -------------------------------
                            link = resp.headers.get("Link")
                            next_url = self._parse_next_link(link)

                            if isinstance(response_data, list):
                                all_items.extend(response_data)
                                url = next_url  # type: ignore[assignment]
                            else:
                                is_list_endpoint = False
                                url = None  # type: ignore[assignment]
                                all_items = response_data  # type: ignore[assignment]

                            break  # success — exit retry loop

                    except aiohttp.ClientError as exc:
                        wait = GITHUB_BACKOFF_BASE * (2 ** attempt)
                        logger.error(
                            "Client error on %s: %s — retrying in %ss "
                            "(attempt %d/%d)",
                            url,
                            exc,
                            wait,
                            attempt + 1,
                            GITHUB_MAX_RETRIES,
                        )
                        await asyncio.sleep(wait)
                        token = self._next_token()
                        headers["Authorization"] = f"token {token}"
            else:
                # Exhausted all retries for this page
                logger.error(
                    "Exhausted %d retries for %s — returning partial data",
                    GITHUB_MAX_RETRIES,
                    url,
                )
                break

        # ---- cache result -----------------------------------------------
        result = all_items if is_list_endpoint else all_items
        self._cache.put(org, endpoint, result, etag)
        return result

    # ------------------------------------------------------------------
    # Stats endpoint helper (handles 202 "computing" response)
    # ------------------------------------------------------------------

    async def _request_stats(
        self, endpoint: str, org: str, max_attempts: int = 3
    ) -> list:
        """Request a ``/stats/*`` endpoint, retrying on 202 (stats computing).

        GitHub returns 202 while it computes statistics in the background.
        We wait 2 seconds between attempts.
        """
        cached_data, _ = self._cache.get(org, endpoint)
        if cached_data is not None:
            logger.debug("Cache hit for stats %s:%s", org, endpoint)
            return cached_data

        session = await self._ensure_session()
        url = f"{GITHUB_API_BASE}{endpoint}"

        for attempt in range(max_attempts):
            token = self._next_token()
            headers = {
                "Authorization": f"token {token}",
            }

            async with self._semaphore:
                try:
                    async with session.get(url, headers=headers) as resp:
                        if resp.status == 202:
                            logger.info(
                                "Stats computing (202) for %s — waiting 2s "
                                "(attempt %d/%d)",
                                endpoint,
                                attempt + 1,
                                max_attempts,
                            )
                            await asyncio.sleep(2)
                            continue

                        if resp.status == 404:
                            logger.warning("404 Not Found: %s", url)
                            return []

                        if resp.status in (403, 429):
                            wait = GITHUB_BACKOFF_BASE * (2 ** attempt)
                            logger.warning(
                                "Rate-limited (%s) on stats %s — retrying in %ss",
                                resp.status,
                                url,
                                wait,
                            )
                            await asyncio.sleep(wait)
                            continue

                        resp.raise_for_status()
                        data = await resp.json()

                        if not isinstance(data, list):
                            data = [data] if data else []

                        self._cache.put(org, endpoint, data)
                        return data

                except aiohttp.ClientError as exc:
                    logger.error("Client error fetching stats %s: %s", url, exc)
                    await asyncio.sleep(2)

        logger.warning(
            "Stats endpoint %s did not resolve after %d attempts", endpoint, max_attempts
        )
        return []

    # ------------------------------------------------------------------
    # Public fetch methods
    # ------------------------------------------------------------------

    async def fetch_org_repos(self, org: str) -> list[dict]:
        """GET /orgs/{org}/repos — all repositories (paginated)."""
        endpoint = f"/orgs/{org}/repos?per_page=100"
        result = await self._request(endpoint, org)
        if isinstance(result, list):
            return result
        return []

    async def fetch_pulls(
        self,
        org: str,
        repo: str,
        state: str = "all",
        days: int = 90,
    ) -> list[dict]:
        """GET /repos/{org}/{repo}/pulls with date filtering.

        GitHub does not natively support a ``since`` parameter on the pulls
        endpoint, so we fetch pages until we hit PRs older than the window.
        """
        endpoint = f"/repos/{org}/{repo}/pulls?state={state}&sort=updated&direction=desc&per_page=100"
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)

        all_pulls = await self._request(endpoint, org)
        if not isinstance(all_pulls, list):
            return []

        filtered: list[dict] = []
        for pr in all_pulls:
            updated = pr.get("updated_at", "")
            if updated:
                try:
                    pr_date = datetime.fromisoformat(updated.replace("Z", "+00:00"))
                    if pr_date < cutoff:
                        continue
                except (ValueError, TypeError):
                    pass
            filtered.append(pr)

        return filtered

    async def fetch_pull_reviews(
        self, org: str, repo: str, pr_number: int
    ) -> list[dict]:
        """GET /repos/{org}/{repo}/pulls/{pr_number}/reviews."""
        endpoint = f"/repos/{org}/{repo}/pulls/{pr_number}/reviews"
        result = await self._request(endpoint, org)
        if isinstance(result, list):
            return result
        return []

    async def fetch_contributor_stats(self, org: str, repo: str) -> list[dict]:
        """GET /repos/{org}/{repo}/stats/contributors (handles 202 retry)."""
        endpoint = f"/repos/{org}/{repo}/stats/contributors"
        return await self._request_stats(endpoint, org)

    async def fetch_commits(
        self, org: str, repo: str, days: int = 90
    ) -> list[dict]:
        """GET /repos/{org}/{repo}/commits with ``since`` parameter."""
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        endpoint = f"/repos/{org}/{repo}/commits?since={since}&per_page=100"
        result = await self._request(endpoint, org)
        if isinstance(result, list):
            return result
        return []

    async def fetch_commit_activity(self, org: str, repo: str) -> list[dict]:
        """GET /repos/{org}/{repo}/stats/commit_activity (handles 202)."""
        endpoint = f"/repos/{org}/{repo}/stats/commit_activity"
        return await self._request_stats(endpoint, org)

    async def fetch_code_frequency(self, org: str, repo: str) -> list[dict]:
        """GET /repos/{org}/{repo}/stats/code_frequency (handles 202)."""
        endpoint = f"/repos/{org}/{repo}/stats/code_frequency"
        return await self._request_stats(endpoint, org)

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------

    async def fetch_all(self, org: str) -> dict:
        """Fetch all deep data for *org* and return a structured dict.

        Steps
        -----
        1. Fetch all repos for the organisation.
        2. Filter to repos pushed in the last 90 days.
        3. Cap at the top 10 most-recently-pushed repos.
        4. For each active repo, fetch pulls, contributor stats, commits,
           commit activity, and code frequency **in parallel**.
        5. For every PR, fetch reviews (batched, concurrency-limited).
        6. Return the assembled result dict.
        """
        logger.info("Starting deep fetch for org=%s", org)

        # -- 1. repos -----------------------------------------------------
        repos = await self.fetch_org_repos(org)
        if not repos:
            logger.warning("No repos found for org=%s", org)
            return {
                "repos": [],
                "pulls": {},
                "reviews": {},
                "contributor_stats": {},
                "commits": {},
                "commit_activity": {},
                "code_frequency": {},
            }

        # -- 2. filter to active repos (pushed in last 90 days) ----------
        cutoff = datetime.now(timezone.utc) - timedelta(days=90)
        active_repos: list[dict] = []
        for repo in repos:
            pushed_at = repo.get("pushed_at", "")
            if not pushed_at:
                continue
            try:
                pushed_date = datetime.fromisoformat(
                    pushed_at.replace("Z", "+00:00")
                )
                if pushed_date >= cutoff:
                    active_repos.append(repo)
            except (ValueError, TypeError):
                continue

        # -- 3. cap at top 10 most recently pushed -----------------------
        active_repos.sort(key=lambda r: r.get("pushed_at", ""), reverse=True)
        active_repos = active_repos[:10]

        logger.info(
            "org=%s — %d total repos, %d active, capped at %d",
            org,
            len(repos),
            len(active_repos),
            len(active_repos),
        )

        repo_names = [r["name"] for r in active_repos]

        # -- 4. parallel per-repo fetches --------------------------------
        pulls_map: dict[str, list[dict]] = {}
        contributor_stats_map: dict[str, list[dict]] = {}
        commits_map: dict[str, list[dict]] = {}
        commit_activity_map: dict[str, list[dict]] = {}
        code_frequency_map: dict[str, list[dict]] = {}

        async def _fetch_repo_data(repo_name: str) -> None:
            """Fetch all supplementary data for a single repo."""
            (
                pulls,
                contrib_stats,
                commits,
                commit_act,
                code_freq,
            ) = await asyncio.gather(
                self.fetch_pulls(org, repo_name),
                self.fetch_contributor_stats(org, repo_name),
                self.fetch_commits(org, repo_name),
                self.fetch_commit_activity(org, repo_name),
                self.fetch_code_frequency(org, repo_name),
            )
            pulls_map[repo_name] = pulls
            contributor_stats_map[repo_name] = contrib_stats
            commits_map[repo_name] = commits
            commit_activity_map[repo_name] = commit_act
            code_frequency_map[repo_name] = code_freq

        await asyncio.gather(
            *[_fetch_repo_data(name) for name in repo_names]
        )

        # -- 5. fetch reviews for every PR (batched) ---------------------
        reviews_map: dict[str, dict[int, list[dict]]] = {
            name: {} for name in repo_names
        }

        async def _fetch_review(
            repo_name: str, pr_number: int
        ) -> tuple[str, int, list[dict]]:
            reviews = await self.fetch_pull_reviews(org, repo_name, pr_number)
            return repo_name, pr_number, reviews

        review_tasks = []
        for repo_name in repo_names:
            for pr in pulls_map.get(repo_name, []):
                pr_number = pr.get("number")
                if pr_number is not None:
                    review_tasks.append(
                        _fetch_review(repo_name, pr_number)
                    )

        if review_tasks:
            logger.info(
                "Fetching reviews for %d PRs across %d repos",
                len(review_tasks),
                len(repo_names),
            )
            review_results = await asyncio.gather(*review_tasks)
            for repo_name, pr_number, reviews in review_results:
                reviews_map[repo_name][pr_number] = reviews

        # -- 6. assemble result -------------------------------------------
        result = {
            "repos": active_repos,
            "pulls": pulls_map,
            "reviews": reviews_map,
            "contributor_stats": contributor_stats_map,
            "commits": commits_map,
            "commit_activity": commit_activity_map,
            "code_frequency": code_frequency_map,
        }

        logger.info("Deep fetch complete for org=%s", org)
        return result
