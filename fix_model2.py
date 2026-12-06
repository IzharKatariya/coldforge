import os

OLD = "openai/gpt-oss-120b"
NEW = "openai/gpt-oss-120b"

EXTENSIONS = {".py", ".yaml", ".yml", ".txt", ".md", ".json", ".toml", ".env", ".cfg"}
SKIP_DIRS = {".git", "__pycache__", ".ruff_cache", ".pytest_cache", "node_modules", ".venv", "venv"}

changed_files = []

for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
    for filename in files:
        ext = os.path.splitext(filename)[1]
        if ext not in EXTENSIONS:
            continue
        filepath = os.path.join(root, filename)
        try:
            text = open(filepath, "r", encoding="utf-8").read()
        except (UnicodeDecodeError, PermissionError):
            continue
        if OLD not in text:
            continue
        new_text = text.replace(OLD, NEW)
        open(filepath, "w", encoding="utf-8").write(new_text)
        count = text.count(OLD)
        changed_files.append((filepath, count))
        print(f"  fixed {count}x  →  {filepath}")

print()
if changed_files:
    print(f"Done. {len(changed_files)} file(s) updated.")
else:
    print("No occurrences found — nothing changed.")