"""
crawl_github_skills.py — Crawl real skill .md files from open-source communities.

Primary sources (matching SkillRouter paper's data origin):
  1. Claude Skill Registry Core (Majiayu000/claude-skill-registry or similar)
     — the exact source used in SkillRouter, 51 categories ~78K skills
  2. SkillsBench repository — tasks/*/skills/SKILL.md files
  3. GitHub code search — files named SKILL.md across public repos
  4. awesome-mcp-servers — MCP tool documentation as markdown

Each skill is stored as:
{
  "id":          "source:repo:skill_name",
  "name":        "skill_name",
  "description": "short description (≤300 chars)",
  "body":        "full markdown body (implementation, usage, examples)",
  "category":    "inferred category",
  "source":      "skillregistry|skillsbench|github",
  "url":         "https://..."
}

This format matches SkillRouter's training format:
  <name> | <description> | <body>

Usage:
    python data/crawl_github_skills.py \
        --out_file data/raw_skills.jsonl \
        --max_skills 80000 \
        --github_token $GITHUB_TOKEN
"""

import os
import re
import json
import time
import base64
import hashlib
import argparse
import tarfile
import shutil
import requests
import subprocess
from pathlib import Path
from typing import List, Dict, Optional, Iterator
from collections import Counter

# ---------------------------------------------------------------------------
# Skill Registry categories (from SkillRouter paper: 51 categories)
# ---------------------------------------------------------------------------
KNOWN_CATEGORIES = [
    "code_execution", "web_search", "file_system", "database", "api_integration",
    "data_analysis", "communication", "ai_ml", "devops", "security",
    "finance", "knowledge_retrieval", "text_processing", "image_processing",
    "math_computation", "system_admin", "network", "testing", "documentation",
    "version_control", "monitoring", "deployment", "authentication", "caching",
    "logging", "scheduling", "notification", "translation", "summarization",
    "code_review", "debugging", "profiling", "visualization", "scraping",
    "pdf_processing", "email", "calendar", "browser_automation", "cli_tools",
    "cloud_storage", "vector_db", "graph_db", "time_series", "geospatial",
    "audio", "video", "healthcare", "legal", "education", "robotics", "general"
]


def infer_category(name: str, description: str, body: str) -> str:
    text = (name + " " + description + " " + body[:200]).lower()
    scores = {}
    keywords = {
        "code_execution":   ["execute", "run code", "python", "bash", "shell", "sandbox"],
        "web_search":       ["search", "google", "bing", "web search", "browse", "scrape"],
        "file_system":      ["file", "read file", "write file", "directory", "path"],
        "database":         ["database", "sql", "query", "postgres", "mysql", "sqlite"],
        "api_integration":  ["api", "rest", "http", "request", "endpoint", "webhook"],
        "data_analysis":    ["analyze", "dataframe", "pandas", "statistics", "csv", "excel"],
        "communication":    ["email", "slack", "discord", "notify", "message", "send"],
        "ai_ml":            ["llm", "embedding", "model", "inference", "vector", "gpt"],
        "devops":           ["docker", "kubernetes", "deploy", "ci/cd", "pipeline"],
        "security":         ["security", "auth", "encrypt", "vulnerability", "pentest"],
        "finance":          ["finance", "stock", "trading", "price", "currency", "market"],
        "knowledge_retrieval": ["retrieval", "rag", "knowledge base", "document search"],
        "text_processing":  ["summarize", "translate", "parse", "extract text", "nlp"],
        "version_control":  ["git", "github", "commit", "branch", "pull request"],
        "browser_automation": ["browser", "selenium", "playwright", "puppeteer", "click"],
        "healthcare":       ["medical", "clinical", "patient", "diagnosis", "health"],
        "geospatial":       ["geo", "map", "location", "coordinates", "spatial"],
    }
    for cat, kws in keywords.items():
        scores[cat] = sum(1 for kw in kws if kw in text)
    best = max(scores.items(), key=lambda x: x[1])
    return best[0] if best[1] > 0 else "general"


# ---------------------------------------------------------------------------
# Markdown skill parser
# ---------------------------------------------------------------------------

def parse_skill_md(content: str, name_hint: str = "") -> Dict:
    """
    Parse a SKILL.md file into {name, description, body}.

    Handles two formats:
    1. YAML frontmatter (--- delimited) with name/description/category fields
    2. SkillsBench format:
         # Skill Name
         Brief description on first paragraph.

    Returns dict with name, description, body.
    """
    raw = content.strip()
    fm_name = ""
    fm_desc = ""
    fm_category = ""

    # --- Parse optional YAML frontmatter ---
    if raw.startswith("---"):
        parts = raw.split("---", 2)  # ['', yaml_block, rest]
        if len(parts) >= 3:
            yaml_block = parts[1]
            raw = parts[2].strip()
            for line in yaml_block.strip().split("\n"):
                m = re.match(r'^(\w[\w\-]*):\s*(.*)', line)
                if m:
                    key, val = m.group(1).strip().lower(), m.group(2).strip()
                    if key == "name":
                        fm_name = val
                    elif key == "description":
                        fm_desc = val
                    elif key == "category":
                        fm_category = val

    lines = raw.split("\n")

    # Extract name from first heading or frontmatter or file name hint
    name = fm_name or name_hint
    start_idx = 0
    if lines and lines[0].startswith("#"):
        heading_name = re.sub(r'^#+\s*', '', lines[0]).strip()
        heading_name = re.sub(r'[^\w\s\-]', '', heading_name).strip()
        heading_name = re.sub(r'\s+', '_', heading_name).lower()[:60]
        if not name:
            name = heading_name
        start_idx = 1

    if not name:
        name = name_hint or "unknown_skill"
    # Normalize name
    name = re.sub(r'[^\w\s\-]', '', name).strip()
    name = re.sub(r'\s+', '_', name).lower()[:60]

    # Description: prefer frontmatter, then first paragraph
    description = fm_desc
    body_start = start_idx
    if not description:
        for i, line in enumerate(lines[start_idx:], start=start_idx):
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                description = stripped[:300]
                body_start = start_idx
                break
            elif stripped.startswith("#"):
                body_start = i
                break

    # Everything from body_start onward = body
    body = "\n".join(lines[body_start:]).strip()

    # If description not found, use first sentence of body
    if not description and body:
        first_sentence = re.split(r'[.!?\n]', body)[0].strip()
        description = first_sentence[:300]

    return {
        "name":        name,
        "description": description,
        "body":        body,
    }


# ---------------------------------------------------------------------------
# GitHub API helper
# ---------------------------------------------------------------------------

class GitHubClient:
    BASE = "https://api.github.com"

    def __init__(self, token: Optional[str] = None):
        self.token = token
        self.rate_limited = False
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    def get(self, url: str, params: dict = None) -> dict:
        for attempt in range(3):
            try:
                r = self.session.get(url, params=params, timeout=20)
                if r.status_code == 403:
                    self.rate_limited = True
                    reset = int(r.headers.get("X-RateLimit-Reset", time.time() + 60))
                    wait = max(reset - time.time() + 2, 5)
                    print(f"  Rate limited. Waiting {wait:.0f}s...")
                    time.sleep(wait)
                    continue
                if r.status_code in (404, 422):
                    return {}
                r.raise_for_status()
                return r.json()
            except Exception as e:
                if attempt == 2:
                    return {}
                time.sleep(2 ** attempt)
        return {}

    def get_file_content(self, owner: str, repo: str, path: str) -> str:
        data = self.get(f"{self.BASE}/repos/{owner}/{repo}/contents/{path}")
        if not data or "content" not in data:
            return ""
        try:
            return base64.b64decode(data["content"]).decode("utf-8", errors="replace")
        except Exception:
            return ""

    def get_tree(self, owner: str, repo: str, branch: str = "main") -> List[dict]:
        for b in [branch, "master"]:
            data = self.get(
                f"{self.BASE}/repos/{owner}/{repo}/git/trees/{b}",
                {"recursive": "1"}
            )
            if data.get("tree"):
                return data["tree"]
        return []

    def search_repos(self, query: str, max_results: int = 500) -> List[dict]:
        repos, page = [], 1
        while len(repos) < max_results:
            data = self.get(f"{self.BASE}/search/repositories", {
                "q": query, "sort": "stars", "order": "desc",
                "per_page": 30, "page": page
            })
            items = data.get("items", [])
            if not items:
                break
            repos.extend(items)
            page += 1
            time.sleep(0.5)
        return repos[:max_results]

    def search_code(self, query: str, max_results: int = 100) -> List[dict]:
        """Search GitHub code (requires auth for full results)."""
        results, page = [], 1
        while len(results) < max_results:
            data = self.get(f"{self.BASE}/search/code", {
                "q": query, "per_page": 30, "page": page
            })
            items = data.get("items", [])
            if not items:
                break
            results.extend(items)
            page += 1
            time.sleep(1)
        return results[:max_results]


# ---------------------------------------------------------------------------
# Local git clone helpers
# ---------------------------------------------------------------------------

def ensure_repo_snapshot(owner: str, repo: str, cache_dir: str) -> Optional[Path]:
    cache_root = Path(cache_dir)
    repo_dir = cache_root / f"{owner}__{repo}"
    tmp_dir = cache_root / f".tmp_{owner}__{repo}"
    archive_path = cache_root / f"{owner}__{repo}.tar.gz"
    cache_root.mkdir(parents=True, exist_ok=True)

    if repo_dir.exists() and any(repo_dir.iterdir()):
        return repo_dir

    branches = ["main", "master"]
    for branch in branches:
        url = f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/{branch}"
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                if r.status_code == 404:
                    continue
                r.raise_for_status()
                with open(archive_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)

            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(tmp_dir)

            extracted_dirs = [p for p in tmp_dir.iterdir() if p.is_dir()]
            if not extracted_dirs:
                raise RuntimeError("archive extracted with no top-level directory")

            extracted_root = extracted_dirs[0]
            if repo_dir.exists():
                shutil.rmtree(repo_dir)
            shutil.move(str(extracted_root), str(repo_dir))
            shutil.rmtree(tmp_dir, ignore_errors=True)
            archive_path.unlink(missing_ok=True)
            return repo_dir
        except Exception as e:
            print(f"  Snapshot download failed for {owner}/{repo}@{branch}: {e}")
            archive_path.unlink(missing_ok=True)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            continue

    repo_url = f"https://github.com/{owner}/{repo}.git"
    try:
        if repo_dir.exists():
            subprocess.run(
                ["git", "-C", str(repo_dir), "fetch", "--depth=1", "origin"],
                check=True,
                capture_output=True,
                timeout=120,
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "reset", "--hard", "origin/HEAD"],
                check=True,
                capture_output=True,
                timeout=120,
            )
        else:
            subprocess.run(
                ["git", "clone", "--filter=blob:none", "--depth=1", repo_url, str(repo_dir)],
                check=True,
                capture_output=True,
                timeout=240,
            )
        return repo_dir
    except Exception as e:
        print(f"  Failed to snapshot/clone {owner}/{repo}: {e}")
        return None


def iter_local_markdown_files(repo_dir: Path) -> Iterator[Path]:
    for path in repo_dir.rglob("*.md"):
        yield path


def select_registry_skill_files(repo_dir: Path, max_candidates: Optional[int] = None) -> List[Path]:
    skills_root = repo_dir / "skills"
    if not skills_root.exists():
        return []

    category_groups = {}
    for category_dir in sorted(p for p in skills_root.iterdir() if p.is_dir()):
        files = sorted(category_dir.rglob("SKILL.md")) + sorted(category_dir.rglob("skill.md"))
        if files:
            category_groups[category_dir.name] = files

    selected = []
    pointers = {cat: 0 for cat in category_groups}
    active = True
    while active and (max_candidates is None or len(selected) < max_candidates):
        active = False
        for cat in sorted(category_groups):
            idx = pointers[cat]
            files = category_groups[cat]
            if idx >= len(files):
                continue
            selected.append(files[idx])
            pointers[cat] += 1
            active = True
            if max_candidates is not None and len(selected) >= max_candidates:
                break
    return selected


def quality_filter(skills: List[Dict], min_body_chars: int = 120, min_desc_chars: int = 12) -> List[Dict]:
    filtered = []
    removed = Counter()
    banned_names = {"skill", "unknown_skill", "readme", "index"}

    for skill in skills:
        name = skill.get("name", "").strip().lower()
        desc = skill.get("description", "").strip()
        body = skill.get("body", "").strip()

        if not name or name in banned_names:
            removed["bad_name"] += 1
            continue
        if len(body) < min_body_chars:
            removed["short_body"] += 1
            continue
        if body.lower().startswith("<!doctype html"):
            removed["html_body"] += 1
            continue
        if len(desc) < min_desc_chars:
            removed["short_description"] += 1
            continue

        filtered.append(skill)

    if removed:
        print(f"Quality filter removed: {dict(removed)}")
    return filtered


# ---------------------------------------------------------------------------
# Source 1: Claude Skill Registry (primary source from SkillRouter paper)
# ---------------------------------------------------------------------------

SKILL_REGISTRY_REPOS = [
    # Possible repos matching "Majiayu000" / Claude Skill Registry Core
    ("majiayu000",  "claude-skill-registry"),
    ("majiayu000",  "skills"),
    ("anthropics",  "claude-skills"),
    # Community skill repos
    ("benchflow-ai", "skillsbench"),
]

def crawl_skill_registry(
    client: GitHubClient,
    cache_dir: Optional[str] = None,
    prefer_git_clone: bool = False,
    max_candidates: Optional[int] = None,
) -> List[Dict]:
    """Crawl Claude Skill Registry — SkillRouter's primary data source."""
    skills = []
    for owner, repo in SKILL_REGISTRY_REPOS:
        print(f"  Trying skill registry: {owner}/{repo}")
        use_git_clone = bool(cache_dir) and (prefer_git_clone or not client.token or client.rate_limited)
        repo_dir = ensure_repo_snapshot(owner, repo, cache_dir) if use_git_clone else None

        if use_git_clone and repo_dir is None:
            continue

        if repo_dir is not None:
            md_files = select_registry_skill_files(repo_dir, max_candidates=max_candidates)
            print(f"    Found {len(md_files)} local skill .md files in {owner}/{repo}")

            for md_path in md_files:
                rel_path = md_path.relative_to(repo_dir)
                content = md_path.read_text(encoding="utf-8", errors="replace")
                if not content or len(content) < 50:
                    continue

                name_hint = md_path.stem.lower()
                if name_hint in ("skill", "readme", "index"):
                    name_hint = md_path.parent.name.lower()

                parsed = parse_skill_md(content, name_hint=name_hint)
                if not parsed["description"] and not parsed["body"]:
                    continue

                skill_id = f"registry:{owner}/{repo}:{parsed['name']}"
                skills.append({
                    "id":          skill_id,
                    "name":        parsed["name"],
                    "description": parsed["description"],
                    "body":        parsed["body"],
                    "category":    infer_category(parsed["name"], parsed["description"], parsed["body"]),
                    "source":      "skillregistry",
                    "url":         f"https://github.com/{owner}/{repo}/blob/main/{rel_path.as_posix()}",
                })
                if max_candidates is not None and len(skills) >= max_candidates:
                    break
            if max_candidates is not None and len(skills) >= max_candidates:
                break
            continue

        tree = client.get_tree(owner, repo)
        if not tree:
            continue

        md_files = [
            f for f in tree
            if f.get("type") == "blob"
            and f["path"].endswith(".md")
            and (
                "skill" in f["path"].lower()
                or f["path"].lower().endswith("skill.md")
                or "/skills/" in f["path"].lower()
            )
        ]
        print(f"    Found {len(md_files)} skill .md files in {owner}/{repo}")

        for file_info in md_files:
            content = client.get_file_content(owner, repo, file_info["path"])
            if not content or len(content) < 50:
                continue

            name_hint = Path(file_info["path"]).stem.lower()
            if name_hint in ("skill", "readme", "index"):
                name_hint = Path(file_info["path"]).parent.name.lower()

            parsed = parse_skill_md(content, name_hint=name_hint)
            if not parsed["description"] and not parsed["body"]:
                continue

            skill_id = f"registry:{owner}/{repo}:{parsed['name']}"
            skills.append({
                "id":          skill_id,
                "name":        parsed["name"],
                "description": parsed["description"],
                "body":        parsed["body"],
                "category":    infer_category(parsed["name"], parsed["description"], parsed["body"]),
                "source":      "skillregistry",
                "url":         f"https://github.com/{owner}/{repo}/blob/main/{file_info['path']}",
            })
            time.sleep(0.1)
            if max_candidates is not None and len(skills) >= max_candidates:
                break

        if max_candidates is not None and len(skills) >= max_candidates:
            break

    print(f"  Skill registry total: {len(skills)} skills")
    return skills


# ---------------------------------------------------------------------------
# Source 2: SkillsBench repository
# ---------------------------------------------------------------------------

def crawl_skillsbench(
    client: GitHubClient,
    repo_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> List[Dict]:
    """Crawl SkillsBench tasks/*/skills/SKILL.md files."""
    skills = []
    owner, repo = "benchflow-ai", "skillsbench"

    if repo_dir is None and cache_dir:
        cloned_dir = ensure_repo_snapshot(owner, repo, cache_dir)
        if cloned_dir is not None:
            repo_dir = str(cloned_dir)

    if repo_dir and Path(repo_dir).exists():
        # Use local clone
        for skill_path in Path(repo_dir).rglob("SKILL.md"):
            content = skill_path.read_text(encoding="utf-8", errors="replace")
            domain  = skill_path.parts[-4] if len(skill_path.parts) >= 4 else "general"
            task    = skill_path.parts[-3] if len(skill_path.parts) >= 3 else "unknown"
            name_hint = f"{domain}_{task}"

            parsed = parse_skill_md(content, name_hint=name_hint)
            skill_id = f"skillsbench:{domain}:{task}"
            skills.append({
                "id":          skill_id,
                "name":        parsed["name"],
                "description": parsed["description"],
                "body":        parsed["body"],
                "category":    domain,
                "source":      "skillsbench",
                "url":         f"https://github.com/{owner}/{repo}",
            })
    else:
        # Try via API
        print(f"  Crawling SkillsBench via API: {owner}/{repo}")
        tree = client.get_tree(owner, repo)
        skill_files = [
            f for f in tree
            if f.get("type") == "blob"
            and f["path"].lower().endswith("skill.md")
        ]
        print(f"    Found {len(skill_files)} SKILL.md files")

        for file_info in skill_files:
            content = client.get_file_content(owner, repo, file_info["path"])
            if not content:
                continue
            parts    = file_info["path"].split("/")
            domain   = parts[1] if len(parts) >= 3 else "general"
            task     = parts[2] if len(parts) >= 4 else "unknown"
            name_hint = f"{domain}_{task}"

            parsed = parse_skill_md(content, name_hint=name_hint)
            skill_id = f"skillsbench:{domain}:{task}"
            skills.append({
                "id":          skill_id,
                "name":        parsed["name"],
                "description": parsed["description"],
                "body":        parsed["body"],
                "category":    domain,
                "source":      "skillsbench",
                "url":         f"https://github.com/{owner}/{repo}/blob/main/{file_info['path']}",
            })
            time.sleep(0.1)

    print(f"  SkillsBench total: {len(skills)} skills")
    return skills


# ---------------------------------------------------------------------------
# Source 3: GitHub SKILL.md / Claude Code skills search
# ---------------------------------------------------------------------------

GITHUB_SEARCH_QUERIES = [
    # Direct skill file searches
    'filename:SKILL.md "## Instructions"',
    'filename:SKILL.md "## Description"',
    'filename:SKILL.md "## Usage"',
    # Claude Code community skills
    'path:.claude/skills extension:md "skill"',
    # MCP server documentation (tool docs as markdown)
    'filename:README.md "mcp" "tools" "## Tools" stars:>5',
    # Agent skill repositories
    'topic:agent-skills extension:md filename:skill',
    'topic:mcp-server "## Tools" extension:md stars:>10',
]

def crawl_github_skill_files(client: GitHubClient, max_per_query: int = 200) -> List[Dict]:
    """Search GitHub for SKILL.md files and extract skill content."""
    skills = []
    seen_repos = set()

    for query in GITHUB_SEARCH_QUERIES:
        print(f"  Code search: {query[:60]}...")
        results = client.search_code(query, max_results=max_per_query)

        for item in results:
            repo_full = item["repository"]["full_name"]
            file_path = item["path"]
            owner, repo_name = repo_full.split("/", 1)

            if repo_full in seen_repos and file_path not in ["SKILL.md", "skill.md"]:
                continue

            content = client.get_file_content(owner, repo_name, file_path)
            if not content or len(content) < 100:
                continue

            name_hint = Path(file_path).stem.lower()
            if name_hint in ("readme", "index"):
                name_hint = repo_name.lower().replace("-", "_")

            # For README files, only take a subset of sections as "skills"
            if file_path.lower() == "readme.md":
                sub_skills = _extract_tool_sections_from_readme(
                    content, repo_full, item["repository"].get("html_url", "")
                )
                skills.extend(sub_skills)
                seen_repos.add(repo_full)
                continue

            parsed = parse_skill_md(content, name_hint=name_hint)
            if len(parsed["body"]) < 50:
                continue

            skill_id = f"github:{repo_full}:{parsed['name']}"
            skills.append({
                "id":          skill_id,
                "name":        parsed["name"],
                "description": parsed["description"],
                "body":        parsed["body"],
                "category":    infer_category(parsed["name"], parsed["description"], parsed["body"]),
                "source":      "github",
                "url":         item["repository"].get("html_url", ""),
            })
            time.sleep(0.15)

    print(f"  GitHub file search total: {len(skills)} skills")
    return skills


def _extract_tool_sections_from_readme(content: str, repo_full: str, url: str) -> List[Dict]:
    """Extract individual tool/skill sections from a README."""
    skills = []
    # Find ## Tools or ## Available Tools section
    tool_section_match = re.search(
        r'## (?:Available )?Tools?\n([\s\S]+?)(?=\n## |\Z)', content, re.I
    )
    if not tool_section_match:
        return []

    tool_section = tool_section_match.group(1)
    # Each ### subsection is a tool
    for m in re.finditer(r'###\s+(.+?)\n([\s\S]+?)(?=\n###|\Z)', tool_section):
        tool_name = m.group(1).strip()
        tool_body = m.group(2).strip()
        if len(tool_body) < 30:
            continue

        name = re.sub(r'[^\w]', '_', tool_name.lower())[:50]
        first_line = tool_body.split('\n')[0].strip('`').strip()
        description = first_line[:300]

        skills.append({
            "id":          f"github:{repo_full}:{name}",
            "name":        name,
            "description": description,
            "body":        tool_body,
            "category":    infer_category(name, description, tool_body),
            "source":      "github",
            "url":         url,
        })
    return skills


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate(skills: List[Dict]) -> List[Dict]:
    seen = set()
    result = []
    for s in skills:
        # Key: name + first 100 chars of description
        raw = f"{s['name']}:{s['description'][:100]}"
        key = hashlib.md5(raw.encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            result.append(s)
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_file",      default="data/raw_skills.jsonl")
    parser.add_argument("--max_skills",    type=int, default=80000)
    parser.add_argument("--github_token",  default=os.environ.get("GITHUB_TOKEN"))
    parser.add_argument("--skillsbench_dir", default=None,
                        help="Local clone of SkillsBench repo (optional)")
    parser.add_argument("--repo_cache_dir", default="data/.repo_cache",
                        help="Local cache dir for git-cloned repos used to bypass GitHub API limits.")
    parser.add_argument("--prefer_git_clone", action="store_true",
                        help="Prefer git clone over GitHub API for curated repos.")
    parser.add_argument("--include_code_search", action="store_true",
                        help="Include GitHub code search results. Recommended only with a GitHub token.")
    parser.add_argument("--resume",        action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_file) or ".", exist_ok=True)
    client = GitHubClient(token=args.github_token)

    # Load existing skills if resuming
    seen_ids = set()
    all_skills = []
    if args.resume and os.path.exists(args.out_file):
        with open(args.out_file) as f:
            for line in f:
                try:
                    s = json.loads(line)
                    seen_ids.add(s["id"])
                    all_skills.append(s)
                except Exception:
                    pass
        print(f"Resuming: {len(all_skills)} existing skills")

    def add_skills(new_skills: List[Dict]):
        added = 0
        for s in new_skills:
            if s["id"] not in seen_ids and len(all_skills) < args.max_skills:
                seen_ids.add(s["id"])
                all_skills.append(s)
                added += 1
        return added

    # ── Source 1: Claude Skill Registry ───────────────────────────────────────
    print("\n=== Source 1: Claude Skill Registry ===")
    registry_skills = crawl_skill_registry(
        client,
        cache_dir=args.repo_cache_dir,
        prefer_git_clone=args.prefer_git_clone,
        max_candidates=max(2000, min(args.max_skills * 2, 50000)),
    )
    n = add_skills(registry_skills)
    print(f"Added {n} skills from registry. Total: {len(all_skills)}")

    # ── Source 2: SkillsBench ─────────────────────────────────────────────────
    print("\n=== Source 2: SkillsBench ===")
    bench_skills = crawl_skillsbench(
        client,
        repo_dir=args.skillsbench_dir,
        cache_dir=args.repo_cache_dir,
    )
    n = add_skills(bench_skills)
    print(f"Added {n} skills from SkillsBench. Total: {len(all_skills)}")

    # ── Source 3: GitHub SKILL.md search ──────────────────────────────────────
    if len(all_skills) < args.max_skills and (args.include_code_search or args.github_token):
        print("\n=== Source 3: GitHub SKILL.md search ===")
        github_skills = crawl_github_skill_files(client, max_per_query=300)
        n = add_skills(github_skills)
        print(f"Added {n} skills from GitHub. Total: {len(all_skills)}")
    elif len(all_skills) < args.max_skills:
        print("\n=== Source 3: GitHub SKILL.md search skipped ===")
        print("  Skipping code search because no GitHub token is available.")

    # Deduplicate and write
    all_skills = deduplicate(all_skills)
    all_skills = quality_filter(all_skills)
    print(f"\nTotal unique high-quality skills after dedup/filter: {len(all_skills)}")

    with open(args.out_file, "w") as f:
        for s in all_skills:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"Saved to {args.out_file}")

    # Stats
    cats = Counter(s["category"] for s in all_skills)
    srcs = Counter(s["source"]   for s in all_skills)
    print(f"\nSource distribution:")
    for src, count in srcs.most_common():
        print(f"  {src:20s} {count:6d}")
    print(f"\nTop 15 categories:")
    for cat, count in cats.most_common(15):
        print(f"  {cat:30s} {count:6d}")


if __name__ == "__main__":
    main()
