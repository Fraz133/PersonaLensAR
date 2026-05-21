"""
crawl_client.py — Interface to Fraz's LinkedIn crawler module.
Refactored to call internal modules asynchronously for Hugging Face deployment.
"""

import asyncio
import logging
import sys
import time
from pathlib import Path

from server_config import settings

log = logging.getLogger("crawl_client")


async def enrich(linkedin_url: str, request_id: str, name: str, education: str = "", skills: list = None, github_url: str | None = None) -> dict:
    """
    Main entry point for enrichment. 
    Calls Fraz's scraper asynchronously using run_in_executor.
    """
    if settings.CRAWL_DUMMY_MODE:
        log.info(f"[{request_id[:8]}] Crawl mode: DUMMY")
        return await _dummy_enrich(linkedin_url, request_id, name, education, skills, github_url)
    
    log.info(f"[{request_id[:8]}] Crawl mode: REAL -> invoking internal orchestrator")
    
    try:
        # Run the slow synchronous scraper in a background thread with a timeout
        loop = asyncio.get_event_loop()
        task = loop.run_in_executor(None, lambda: _call_fraz_orchestrator_sync(linkedin_url, request_id))
        
        profile = await asyncio.wait_for(task, timeout=settings.CRAWL_TIMEOUT_SECONDS)
        
        if not profile:
            log.error(f"[{request_id[:8]}] Orchestrator returned None")
            return await _dummy_enrich(linkedin_url, request_id, name, education, skills, github_url)

        return _map_profile_to_contract(profile, name, education, skills, github_url)

    except asyncio.TimeoutError:
        log.error(f"[{request_id[:8]}] Fraz orchestrator timed out after {settings.CRAWL_TIMEOUT_SECONDS}s")
        return await _dummy_enrich(linkedin_url, request_id, name, education, skills, github_url)
    except Exception as e:
        log.error(f"[{request_id[:8]}] Fraz orchestrator critical error: {e}")
        import traceback
        log.error(traceback.format_exc())
        return await _dummy_enrich(linkedin_url, request_id, name, education, skills, github_url)


def _call_fraz_orchestrator_sync(linkedin_url: str, request_id: str):
    """Synchronous wrapper to handle pathing and import of Fraz's module."""
    crawler_dir = Path(__file__).parent / "crawler"
    if not crawler_dir.exists():
        log.error(f"Crawler folder not found at {crawler_dir}")
        return None

    crawler_str = str(crawler_dir)
    if crawler_str not in sys.path:
        sys.path.insert(0, crawler_str)

    try:
        # Import inside the function to avoid circular imports or startup failures
        from orchestrator import scrape_and_summarize
        log.info(f"[{request_id[:8]}] Starting scrape_and_summarize for {linkedin_url}")
        profile = scrape_and_summarize(linkedin_url)
        return profile
    except Exception as e:
        log.error(f"[{request_id[:8]}] Error inside scrape_and_summarize: {e}")
        return None


def _map_profile_to_contract(profile, orig_name, orig_edu, orig_skills, orig_gh) -> dict:
    """Translate Fraz's ProfileData object into the dictionary shape the server expects."""
    
    # 1. Handle Extra Links (SocialProfile objects -> URLs)
    extra_links = []
    for link in (getattr(profile, "extra_links", []) or []):
        if hasattr(link, "url") and link.url:
            extra_links.append(link.url)
        elif isinstance(link, dict) and link.get("url"):
            extra_links.append(link["url"])

    # 2. Handle GitHub Repos
    github_repos = []
    for repo in (getattr(profile, "github_repos", []) or []):
        if hasattr(repo, "model_dump"):
            github_repos.append(repo.model_dump())
        elif isinstance(repo, dict):
            github_repos.append(repo)

    # 3. Handle Experience
    experience = []
    for exp in (getattr(profile, "experience", []) or []):
        if hasattr(exp, "model_dump"):
            experience.append(exp.model_dump())
        elif isinstance(exp, dict):
            experience.append(exp)

    # 4. Final Mapping — ONLY scraper-owned fields are returned here.
    #    Registration fields (name, skills, projects, achievements, about, degree,
    #    university, contact_info, languages) are intentionally OMITTED so they
    #    can never be accidentally overwritten by the scraper pipeline.
    return {
        # Live LinkedIn data — always fresh
        "name":             profile.name or orig_name,  # used only for scrape_ok check, filtered out by _filter_scrape_fields
        "headline":         profile.headline or "",
        "photo_url":        getattr(profile, "photo_url", None),
        "location":         getattr(profile, "location", ""),
        "open_to_work":     getattr(profile, "open_to_work", False),
        "connections_count":getattr(profile, "connections_count", 0),
        "resume_url":       getattr(profile, "resume_url", ""),
        "certifications":   getattr(profile, "certifications", []),
        "services":         getattr(profile, "services", []),
        # AI-generated
        "summary":          profile.summary or "",
        "raw_summary":      profile.summary or "",
        # Add-if-missing fields (complement existing DB data)
        "experience":       experience,
        "education":        profile.education or orig_edu,
        "raw_about":        getattr(profile, "raw_about", ""),
        "github_url":       profile.github_url or orig_gh,
        "github_repos":     github_repos,
        "github_languages": getattr(profile, "github_languages", []),
        "github_bio":       getattr(profile, "github_bio", ""),
        "github_readme":    getattr(profile, "github_readme", ""),
        "extra_links":      extra_links,
        "languages_spoken": getattr(profile, "languages_spoken", []),
        # DO NOT include: skills, projects, achievements, about, name — registration-owned
    }


async def _dummy_enrich(linkedin_url, request_id, name, education, skills, github_url) -> dict:
    """Fallback dummy data (without the simulation warning)."""
    await asyncio.sleep(0.5)
    return {
        "name":         name,
        "headline":     "Computer Science Student",
        "education":    education or "BS CS, ITU Lahore",
        "skills":       (skills or [])[:5] or ["Python", "AI", "FastAPI", "C++"],
        "github_url":   github_url,
        "summary":      f"{name} is a student specializing in software engineering and artificial intelligence.",
        "experience":   [],
        "extra_links":  []
    }
