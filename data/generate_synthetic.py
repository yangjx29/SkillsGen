"""
[SMOKE TEST ONLY — not for real experiments]

Generate a tiny synthetic dataset to verify the training pipeline works end-to-end
before running the real data pipeline.

For real training data use:
  1. python data/crawl_github_skills.py     → data/raw_skills.jsonl  (real .md skills)
  2. python data/generate_questions.py      → data/train_pairs.jsonl (Qwen3-32B reverse generation)

Note: Skills in the real pipeline are .md files (SKILL.md format from SkillsBench/GitHub),
not JSON. This script uses hardcoded Python dicts only for smoke testing.

Two outputs:
  1. skills.json      — skill library: each skill has name, description, body
  2. train/test.jsonl — training examples: (question, skill_name) pairs

This mirrors the real pipeline:
  crawl_github_skills.py  → raw_skills.jsonl      (equivalent to skills.json here)
  generate_questions.py   → train_questions.jsonl  (equivalent to train.jsonl here)

Run:
    python data/generate_synthetic.py --out_dir data/synthetic \
        --model /home/Dataset/Models/Qwen/Qwen2.5-3B-Instruct
"""

import json
import random
import os
import argparse

# ---------------------------------------------------------------------------
# Layer 1: Skill Library
# Each skill has: name, description, body (code/implementation snippet)
# This is what crawl_github_skills.py produces from real repos.
# ---------------------------------------------------------------------------

SKILL_LIBRARY = {
    "web_search": {
        "name":        "web_search",
        "description": "Search the web for up-to-date information on any topic, "
                       "including news, facts, people, events, and research papers.",
        "body":        "def web_search(query: str) -> list[dict]:\n"
                       "    \"\"\"Search the web and return a list of results.\"\"\"\n"
                       "    results = search_engine.query(query)\n"
                       "    return [{'title': r.title, 'url': r.url, 'snippet': r.snippet}\n"
                       "            for r in results[:10]]",
        "category":    "information_retrieval",
    },
    "calculator": {
        "name":        "calculator",
        "description": "Evaluate mathematical expressions including arithmetic, "
                       "algebra, trigonometry, statistics, and unit conversions.",
        "body":        "def calculator(expression: str) -> float:\n"
                       "    \"\"\"Evaluate a math expression and return the result.\"\"\"\n"
                       "    return eval(expression, {'__builtins__': {}}, math_env)",
        "category":    "computation",
    },
    "file_read": {
        "name":        "file_read",
        "description": "Read the contents of a local file. Supports text files, "
                       "CSV, JSON, and other common formats.",
        "body":        "def file_read(path: str) -> str:\n"
                       "    \"\"\"Read and return the contents of a file.\"\"\"\n"
                       "    with open(path, 'r', encoding='utf-8') as f:\n"
                       "        return f.read()",
        "category":    "file_system",
    },
    "code_exec": {
        "name":        "code_exec",
        "description": "Execute a Python code snippet in a sandboxed environment "
                       "and return its output or result.",
        "body":        "def code_exec(code: str) -> str:\n"
                       "    \"\"\"Execute Python code and capture stdout + return value.\"\"\"\n"
                       "    exec_globals = {}\n"
                       "    exec(code, exec_globals)\n"
                       "    return exec_globals.get('__result__', captured_stdout)",
        "category":    "code_execution",
    },
    "weather": {
        "name":        "weather",
        "description": "Get current weather conditions and forecast for any city or location.",
        "body":        "def weather(location: str, days: int = 1) -> dict:\n"
                       "    \"\"\"Return weather data for a location.\"\"\"\n"
                       "    return weather_api.get(location=location, forecast_days=days)",
        "category":    "data_retrieval",
    },
    "translate": {
        "name":        "translate",
        "description": "Translate text between any two languages using neural machine translation.",
        "body":        "def translate(text: str, target_lang: str, source_lang: str = 'auto') -> str:\n"
                       "    \"\"\"Translate text to the target language.\"\"\"\n"
                       "    return translation_engine.translate(text, target=target_lang, source=source_lang)",
        "category":    "language",
    },
    "summarize": {
        "name":        "summarize",
        "description": "Generate a concise summary of a long document, article, or text passage.",
        "body":        "def summarize(text: str, max_sentences: int = 5) -> str:\n"
                       "    \"\"\"Summarize text into key points.\"\"\"\n"
                       "    return summarizer.run(text, max_sentences=max_sentences)",
        "category":    "text_processing",
    },
    "database": {
        "name":        "database",
        "description": "Query a relational database using SQL. Supports SELECT, "
                       "INSERT, UPDATE, DELETE operations.",
        "body":        "def database(query: str, params: list = None) -> list[dict]:\n"
                       "    \"\"\"Execute a SQL query and return results as list of dicts.\"\"\"\n"
                       "    with db.connect() as conn:\n"
                       "        cursor = conn.execute(query, params or [])\n"
                       "        return [dict(row) for row in cursor.fetchall()]",
        "category":    "database",
    },
}

# ---------------------------------------------------------------------------
# Layer 2: Question templates
# Each template is a (question, answer_with_skill_call) pair.
# Slots use {key} syntax; ALL slots in a pair are filled with the SAME values.
# ---------------------------------------------------------------------------

QUESTION_TEMPLATES = {
    "web_search": [
        ("Find the latest news about {topic}.",
         "I'll search the web: <web_search>(latest {topic} news)"),
        ("Who is the current leader of {country}?",
         "Let me look that up: <web_search>(current leader of {country})"),
        ("What are the best practices for {tech}?",
         "I'll search: <web_search>({tech} best practices 2024)"),
        ("Search for recent research papers on {topic}.",
         "Searching now: <web_search>(recent papers on {topic})"),
        ("Is {tech} still widely used in industry today?",
         "Let me check: <web_search>({tech} industry adoption 2024)"),
    ],
    "calculator": [
        ("What is {a} multiplied by {b}?",
         "Calculating: <calculator>({a} * {b})"),
        ("Calculate the square root of {n}.",
         "Computing: <calculator>(sqrt({n}))"),
        ("What is {a} divided by {b}?",
         "Let me divide: <calculator>({a} / {b})"),
        ("Compute {a} raised to the power of {b}.",
         "Computing power: <calculator>({a} ** {b})"),
        ("What is {a} percent of {n}?",
         "Calculating percentage: <calculator>({a} / 100 * {n})"),
    ],
    "file_read": [
        ("Read the contents of {filename}.",
         "Reading the file: <file_read>({filename})"),
        ("What is in the file {filename}?",
         "Let me check: <file_read>({filename})"),
        ("Load and display the data from {filename}.",
         "Loading file: <file_read>({filename})"),
        ("Show me what's stored in {filename}.",
         "Opening file: <file_read>({filename})"),
        ("Can you open {filename} and tell me what it contains?",
         "Reading: <file_read>({filename})"),
    ],
    "code_exec": [
        ("Run this Python code and tell me the output: {code}",
         "Executing: <code_exec>({code})"),
        ("What does this code return: {code}",
         "Running it: <code_exec>({code})"),
        ("Execute this script: {code}",
         "Running script: <code_exec>({code})"),
        ("I need to test this snippet: {code}",
         "Testing code: <code_exec>({code})"),
    ],
    "weather": [
        ("What is the weather like in {city} today?",
         "Checking weather: <weather>({city})"),
        ("Will it rain in {city} tomorrow?",
         "Getting forecast: <weather>({city})"),
        ("What is the current temperature in {city}?",
         "Fetching temperature: <weather>({city})"),
        ("Is it a good day to go outside in {city}?",
         "Checking conditions: <weather>({city})"),
        ("What's the 3-day forecast for {city}?",
         "Getting forecast: <weather>({city}, days=3)"),
    ],
    "translate": [
        ("Translate '{phrase}' to {lang}.",
         "Translating: <translate>('{phrase}', target_lang='{lang}')"),
        ("How do you say '{phrase}' in {lang}?",
         "Translation: <translate>('{phrase}', target_lang='{lang}')"),
        ("Convert this text to {lang}: {phrase}",
         "Converting: <translate>('{phrase}', target_lang='{lang}')"),
        ("I need the {lang} translation of '{phrase}'.",
         "Translating: <translate>('{phrase}', target_lang='{lang}')"),
    ],
    "summarize": [
        ("Summarize this article about {topic}.",
         "Summarizing: <summarize>(article about {topic})"),
        ("Give me a brief summary of {topic}.",
         "Creating summary: <summarize>({topic})"),
        ("Condense this document on {topic} into key points.",
         "Condensing: <summarize>({topic})"),
        ("What are the main takeaways about {topic}?",
         "Summarizing: <summarize>({topic} main points)"),
        ("I have a long text about {topic}. Can you shorten it?",
         "Summarizing: <summarize>({topic})"),
    ],
    "database": [
        ("Get all {entity} records from the database.",
         "Running query: <database>(SELECT * FROM {entity})"),
        ("Find all {entity} where {condition}.",
         "Database query: <database>(SELECT * FROM {entity} WHERE {condition})"),
        ("How many {entity} are there in total?",
         "Counting: <database>(SELECT COUNT(*) FROM {entity})"),
        ("Retrieve the most recent {entity} entry.",
         "Fetching latest: <database>(SELECT * FROM {entity} ORDER BY id DESC LIMIT 1)"),
        ("List all {entity} sorted by date.",
         "Querying: <database>(SELECT * FROM {entity} ORDER BY created_at DESC)"),
    ],
}

# Slot values — consistent within a pair (filled once per example)
SLOTS = {
    "topic":     ["artificial intelligence", "climate change", "quantum computing",
                  "space exploration", "machine learning", "renewable energy",
                  "biotechnology", "blockchain", "cybersecurity", "robotics"],
    "country":   ["France", "Japan", "Brazil", "Germany", "India", "Canada",
                  "South Korea", "Australia"],
    "tech":      ["Python", "Docker", "Kubernetes", "React", "PostgreSQL",
                  "Redis", "Rust", "TypeScript"],
    "a":         ["12", "25", "47", "100", "256", "37", "88", "15"],
    "b":         ["3", "7", "4", "8", "16", "5", "11", "2"],
    "n":         ["144", "256", "1024", "49", "81", "625", "512", "900"],
    "filename":  ["config.json", "data.csv", "results.txt", "model.pt",
                  "log.txt", "settings.yaml", "output.csv", "report.pdf"],
    "code":      ["print('hello world')", "sum(range(100))",
                  "len([x for x in range(50) if x % 2 == 0])",
                  "sorted([3,1,4,1,5,9,2,6])"],
    "city":      ["Tokyo", "London", "New York", "Paris", "Sydney",
                  "Berlin", "Singapore", "Toronto"],
    "phrase":    ["hello world", "thank you very much", "good morning",
                  "how are you", "nice to meet you", "see you later"],
    "lang":      ["French", "Japanese", "Spanish", "German", "Chinese",
                  "Arabic", "Korean", "Portuguese"],
    "entity":    ["users", "orders", "products", "transactions", "events",
                  "customers", "invoices", "sessions"],
    "condition": ["status = 'active'", "age > 18", "created_at > '2024-01-01'",
                  "amount > 1000", "is_verified = true"],
}


def fill_slots(template: str, slot_values: dict) -> str:
    """Fill all {key} placeholders using the pre-drawn slot_values dict."""
    result = template
    for key, value in slot_values.items():
        result = result.replace(f"{{{key}}}", value)
    return result


def draw_slots(template: str) -> dict:
    """Draw one random value for each slot that appears in the template."""
    import re
    keys = re.findall(r'\{(\w+)\}', template)
    return {k: random.choice(SLOTS[k]) for k in keys if k in SLOTS}


def generate_example(skill_name: str) -> dict:
    """
    Generate one (question, skill) training example.

    Returns dict with:
      question    — the user's natural language query (input to SkillLM)
      skill_name  — which skill should be invoked (label)
      skill_key   — "<skill_name>" format
      full_text   — task + action (for ToolkenGPT-style training, optional)
    """
    q_tpl, a_tpl = random.choice(QUESTION_TEMPLATES[skill_name])

    # Draw slots ONCE and reuse for both question and action → no inconsistency
    combined_template = q_tpl + " " + a_tpl
    slot_values = draw_slots(combined_template)

    question = fill_slots(q_tpl, slot_values)
    action   = fill_slots(a_tpl, slot_values)

    return {
        "question":   question,
        "skill_name": skill_name,
        "skill_key":  f"<{skill_name}>",
        # Full text kept for ToolkenGPT-style training (optional)
        "full_text":  f"Task: {question}\nAction: {action}",
        "action":     action,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir",  default="data/synthetic")
    parser.add_argument("--n_train",  type=int, default=600)
    parser.add_argument("--n_test",   type=int, default=150)
    parser.add_argument("--seed",     type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    skill_names = list(QUESTION_TEMPLATES.keys())
    per_skill_train = args.n_train // len(skill_names)
    per_skill_test  = args.n_test  // len(skill_names)

    train_examples, test_examples = [], []

    for skill_name in skill_names:
        for _ in range(per_skill_train):
            train_examples.append(generate_example(skill_name))
        for _ in range(per_skill_test):
            test_examples.append(generate_example(skill_name))

    random.shuffle(train_examples)
    random.shuffle(test_examples)

    # ── Save skill library (Layer 1) ──────────────────────────────────────────
    skills_path = os.path.join(args.out_dir, "skills.json")
    with open(skills_path, "w") as f:
        json.dump(SKILL_LIBRARY, f, indent=2, ensure_ascii=False)

    # ── Save skill dict (name → id mapping) ───────────────────────────────────
    skill_dict = {f"<{name}>": i for i, name in enumerate(skill_names)}
    dict_path = os.path.join(args.out_dir, "skill_dict.json")
    with open(dict_path, "w") as f:
        json.dump(skill_dict, f, indent=2)

    # ── Save training examples (Layer 2) ─────────────────────────────────────
    train_path = os.path.join(args.out_dir, "train.jsonl")
    test_path  = os.path.join(args.out_dir, "test.jsonl")
    with open(train_path, "w") as f:
        for ex in train_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    with open(test_path, "w") as f:
        for ex in test_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"Saved to {args.out_dir}/")
    print(f"  skills.json      — {len(SKILL_LIBRARY)} skill definitions (name+description+body)")
    print(f"  skill_dict.json  — {len(skill_dict)} skill name→id mappings")
    print(f"  train.jsonl      — {len(train_examples)} training examples")
    print(f"  test.jsonl       — {len(test_examples)} test examples")
    print(f"\nExample training entry:")
    ex = train_examples[0]
    print(f"  question:   {ex['question']}")
    print(f"  skill_name: {ex['skill_name']}")
    print(f"  action:     {ex['action']}")
    print(f"\nExample skill definition (web_search):")
    s = SKILL_LIBRARY["web_search"]
    print(f"  name:        {s['name']}")
    print(f"  description: {s['description'][:80]}...")
    print(f"  body:        {s['body'][:80]}...")


if __name__ == "__main__":
    main()
