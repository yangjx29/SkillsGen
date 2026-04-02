"""
prepare_skillsbench.py — Download and adapt SkillsBench as the test set.

SkillsBench has 86 tasks across 11 domains, each paired with a curated Skill.
We adapt it into our evaluation format:
  - Input:  task description (instruction)
  - Label:  skill domain / skill name
  - Use:    test-only (never for training)

Output:
  data/skillsbench_test.jsonl   — evaluation examples
  data/skillsbench_skills.json  — skill registry for SkillsBench domains

Usage:
    python data/prepare_skillsbench.py --out_dir data/skillsbench
"""

import os
import json
import argparse
import subprocess
import requests
from pathlib import Path
from typing import List, Dict

# SkillsBench GitHub
SKILLSBENCH_REPO = "https://github.com/benchflow-ai/skillsbench"
SKILLSBENCH_RAW  = "https://raw.githubusercontent.com/benchflow-ai/skillsbench/main"

# Known SkillsBench domains (from the paper: 11 domains)
SKILLSBENCH_DOMAINS = [
    "software_engineering",
    "finance",
    "healthcare",
    "cybersecurity",
    "energy",
    "science",
    "data_analysis",
    "geospatial",
    "legal",
    "education",
    "robotics",
]


def try_clone_repo(out_dir: str) -> bool:
    """Try to git clone the SkillsBench repo."""
    if os.path.exists(os.path.join(out_dir, ".git")):
        print("Repo already cloned, pulling latest...")
        try:
            subprocess.run(["git", "-C", out_dir, "pull"], check=True,
                           capture_output=True, timeout=60)
            return True
        except Exception:
            return True  # already have it

    print(f"Cloning {SKILLSBENCH_REPO} to {out_dir}...")
    try:
        subprocess.run(
            ["git", "clone", "--depth=1", SKILLSBENCH_REPO, out_dir],
            check=True, capture_output=True, timeout=120
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"Clone failed: {e.stderr.decode()}")
        return False


def fetch_file(path: str) -> str:
    url = f"{SKILLSBENCH_RAW}/{path}"
    try:
        r = requests.get(url, timeout=15)
        r.raise_for_status()
        return r.text
    except Exception as e:
        print(f"Failed to fetch {url}: {e}")
        return ""


def parse_tasks_from_repo(repo_dir: str) -> List[Dict]:
    """
    Walk the SkillsBench repo structure to find task definitions.
    Expected structure: tasks/<domain>/<task_name>/
      - TASK.md or instruction.md  (task description)
      - skills/SKILL.md            (the paired skill)
    """
    tasks = []
    tasks_dir = Path(repo_dir) / "tasks"

    if not tasks_dir.exists():
        # Try alternative structure
        tasks_dir = Path(repo_dir)

    for domain_dir in sorted(tasks_dir.iterdir()):
        if not domain_dir.is_dir():
            continue
        domain = domain_dir.name.lower().replace("-", "_").replace(" ", "_")

        for task_dir in sorted(domain_dir.iterdir()):
            if not task_dir.is_dir():
                continue

            # Find task description
            instruction = ""
            for fname in ["TASK.md", "task.md", "instruction.md", "README.md"]:
                fpath = task_dir / fname
                if fpath.exists():
                    instruction = fpath.read_text(encoding="utf-8").strip()
                    break

            if not instruction:
                continue

            # Find paired skill
            skill_name = ""
            skill_desc = ""
            skill_dir = task_dir / "skills"
            if skill_dir.exists():
                for fname in ["SKILL.md", "skill.md"]:
                    fpath = skill_dir / fname
                    if fpath.exists():
                        skill_text = fpath.read_text(encoding="utf-8").strip()
                        # Extract name from first line
                        first_line = skill_text.split("\n")[0].strip("# ").strip()
                        skill_name = first_line.lower().replace(" ", "_")[:50]
                        skill_desc = skill_text[:400]
                        break

            if not skill_name:
                skill_name = f"{domain}_skill"

            tasks.append({
                "task_id":     f"skillsbench:{domain}:{task_dir.name}",
                "domain":      domain,
                "instruction": instruction[:1000],
                "skill_name":  skill_name,
                "skill_desc":  skill_desc,
                "source":      "skillsbench",
            })

    return tasks


def create_skill_registry(tasks: List[Dict]) -> Dict[str, int]:
    """Create a skill_dict from all unique skills in SkillsBench."""
    unique_skills = sorted(set(f"<{t['skill_name']}>" for t in tasks))
    return {s: i for i, s in enumerate(unique_skills)}


def tasks_to_test_format(tasks: List[Dict], skill_dict: Dict[str, int]) -> List[Dict]:
    """Convert SkillsBench tasks to our evaluation format."""
    examples = []
    for t in tasks:
        skill_key = f"<{t['skill_name']}>"
        if skill_key not in skill_dict:
            # Map to domain-level skill if exact match not found
            domain_skill = f"<{t['domain']}_skill>"
            skill_key = domain_skill
            if skill_key not in skill_dict:
                skill_key = list(skill_dict.keys())[0]  # fallback

        examples.append({
            "task_id":     t["task_id"],
            "domain":      t["domain"],
            "instruction": t["instruction"],
            "skill_name":  t["skill_name"],
            "skill_key":   skill_key,
            "skill_id":    skill_dict.get(skill_key, -1),
            "source":      "skillsbench",
        })
    return examples


def create_domain_level_test(tasks: List[Dict]) -> tuple:
    """
    Create a simpler domain-level evaluation:
      11 skill classes (one per domain), classify tasks into domains.
    This is more tractable when exact skill names are varied.
    """
    domain_dict = {f"<{d}>": i for i, d in enumerate(SKILLSBENCH_DOMAINS)}

    examples = []
    for t in tasks:
        domain = t["domain"]
        # Normalize domain name
        normalized = None
        for d in SKILLSBENCH_DOMAINS:
            if d in domain or domain in d:
                normalized = d
                break
        if normalized is None:
            normalized = domain

        skill_key = f"<{normalized}>"
        if skill_key not in domain_dict:
            domain_dict[skill_key] = len(domain_dict)

        examples.append({
            "task_id":     t["task_id"],
            "domain":      normalized,
            "instruction": t["instruction"],
            "skill_key":   skill_key,
            "skill_id":    domain_dict[skill_key],
            "source":      "skillsbench_domain",
        })

    return examples, domain_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir",  default="data/skillsbench")
    parser.add_argument("--repo_dir", default=None,
                        help="Local path to cloned SkillsBench repo (optional)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Step 1: Get the repo
    repo_dir = args.repo_dir
    if repo_dir is None:
        repo_dir = os.path.join(args.out_dir, "repo")
        success = try_clone_repo(repo_dir)
        if not success:
            print("Could not clone repo. Creating placeholder test set...")
            # Create a minimal placeholder from known SkillsBench domains
            tasks = _create_placeholder_tasks()
        else:
            tasks = parse_tasks_from_repo(repo_dir)
    else:
        tasks = parse_tasks_from_repo(repo_dir)

    if not tasks:
        print("No tasks found in repo, creating placeholder test set...")
        tasks = _create_placeholder_tasks()

    print(f"Found {len(tasks)} tasks across {len(set(t['domain'] for t in tasks))} domains")

    # Step 2: Create skill registry
    skill_dict = create_skill_registry(tasks)
    print(f"Unique skills: {len(skill_dict)}")

    # Step 3: Domain-level test (primary evaluation)
    domain_examples, domain_dict = create_domain_level_test(tasks)

    # Step 4: Save outputs
    test_path  = os.path.join(args.out_dir, "test.jsonl")
    skill_path = os.path.join(args.out_dir, "skill_dict.json")
    domain_skill_path = os.path.join(args.out_dir, "domain_skill_dict.json")

    with open(test_path, "w") as f:
        for ex in domain_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    with open(skill_path, "w") as f:
        json.dump(skill_dict, f, indent=2, ensure_ascii=False)

    with open(domain_skill_path, "w") as f:
        json.dump(domain_dict, f, indent=2, ensure_ascii=False)

    print(f"\nSaved:")
    print(f"  {test_path}         ({len(domain_examples)} test examples)")
    print(f"  {skill_path}        ({len(skill_dict)} skills)")
    print(f"  {domain_skill_path} ({len(domain_dict)} domain skills)")

    # Domain distribution
    from collections import Counter
    domains = Counter(ex["domain"] for ex in domain_examples)
    print(f"\nDomain distribution:")
    for d, count in sorted(domains.items()):
        print(f"  {d:30s} {count:3d}")


def _create_placeholder_tasks() -> List[Dict]:
    """
    Minimal placeholder if repo can't be cloned.
    Based on known SkillsBench task types from the paper.
    """
    placeholder_tasks = [
        # Software Engineering
        {"domain": "software_engineering", "name": "code_review",
         "instruction": "Review the following Python code for bugs and suggest improvements.",
         "skill": "code_review_skill"},
        {"domain": "software_engineering", "name": "test_generation",
         "instruction": "Write comprehensive unit tests for the given function.",
         "skill": "test_generation_skill"},
        {"domain": "software_engineering", "name": "bug_fix",
         "instruction": "Identify and fix the bug in this code that causes incorrect output.",
         "skill": "debugging_skill"},
        # Finance
        {"domain": "finance", "name": "portfolio_analysis",
         "instruction": "Analyze this portfolio and calculate risk-adjusted returns.",
         "skill": "financial_analysis_skill"},
        {"domain": "finance", "name": "report_parsing",
         "instruction": "Extract key financial metrics from this quarterly earnings report.",
         "skill": "document_parsing_skill"},
        # Healthcare
        {"domain": "healthcare", "name": "clinical_summary",
         "instruction": "Summarize the patient's medical history and flag risk factors.",
         "skill": "medical_summarization_skill"},
        # Cybersecurity
        {"domain": "cybersecurity", "name": "vulnerability_scan",
         "instruction": "Analyze this code for common security vulnerabilities.",
         "skill": "security_analysis_skill"},
        {"domain": "cybersecurity", "name": "log_analysis",
         "instruction": "Identify suspicious patterns in these security logs.",
         "skill": "log_analysis_skill"},
        # Energy
        {"domain": "energy", "name": "grid_optimization",
         "instruction": "Optimize the power grid load distribution based on the given data.",
         "skill": "grid_optimization_skill"},
        # Science
        {"domain": "science", "name": "data_interpretation",
         "instruction": "Interpret the experimental results and draw conclusions.",
         "skill": "scientific_analysis_skill"},
        # Data Analysis
        {"domain": "data_analysis", "name": "eda",
         "instruction": "Perform exploratory data analysis on this dataset and summarize findings.",
         "skill": "data_analysis_skill"},
        # Geospatial
        {"domain": "geospatial", "name": "spatial_query",
         "instruction": "Find all locations within 50km of the given coordinates.",
         "skill": "geospatial_skill"},
    ]

    tasks = []
    for i, t in enumerate(placeholder_tasks):
        tasks.append({
            "task_id":    f"skillsbench:{t['domain']}:{t['name']}",
            "domain":     t["domain"],
            "instruction": t["instruction"],
            "skill_name": t["skill"],
            "skill_desc": f"A skill for {t['domain']} tasks",
            "source":     "skillsbench_placeholder",
        })
    return tasks


if __name__ == "__main__":
    main()
