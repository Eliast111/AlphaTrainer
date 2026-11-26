from pathlib import Path
import fnmatch
import re
import sys

ROOT = Path(__file__).resolve().parent.parent

IGNORED_DIRS = {
    ".git", "__pycache__", "node_modules",
    ".venv", ".venv-flet",
}

BLOCKED_DIRS = {"secrets", "private", "credentials"}

BLOCKED_PATTERNS = [
    ".env", ".env.*", "*.pem", "*.key",
    "*.p12", "*.pfx", "*.keystore",
    "*service-account*.json",
    "*firebase-adminsdk*.json",
    "*credentials*.json",
    "*secrets*.json",
    "*.sqlite", "*.sqlite3", "*.db",
]

TEXT_EXTENSIONS = {
    ".py", ".js", ".ts", ".json", ".toml",
    ".yaml", ".yml", ".ini", ".cfg", ".conf",
    ".md", ".txt", ".html", ".css", ".sh",
}

SECRET_PATTERNS = {
    "CHAVE PRIVADA PEM": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"
    ),
    "CHAVE DE CONTA DE SERVIÇO": re.compile(
        r'"private_key"\s*:\s*"-----BEGIN'
    ),
    "TOKEN GITHUB": re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"
    ),
    "TOKEN SLACK": re.compile(
        r"\bxox[baprs]-[A-Za-z0-9-]{20,}\b"
    ),
    "SEGREDO ATRIBUÍDO DIRETAMENTE": re.compile(
        r"""(?im)^\s*(?:API_KEY|SECRET_KEY|CLIENT_SECRET|ACCESS_TOKEN|PASSWORD)\s*=\s*["']([^"']{12,})["']"""
    ),
}

PLACEHOLDERS = {
    "your_api_key", "your_secret", "change_me",
    "changeme", "replace_me", "placeholder",
    "example", "test", "dummy",
}

def inspect_path(path):
    relative = path.relative_to(ROOT)

    if any(part in IGNORED_DIRS for part in relative.parts):
        return "IGNORADO"

    if any(part.lower() in BLOCKED_DIRS for part in relative.parts):
        return "CAMINHO PRIVADO"

    if any(
        fnmatch.fnmatch(path.name.lower(), pattern.lower())
        for pattern in BLOCKED_PATTERNS
    ):
        return "NOME DE FICHEIRO SENSÍVEL"

    return None

def inspect_content(path):
    if path.suffix.lower() not in TEXT_EXTENSIONS:
        return []

    try:
        if path.stat().st_size > 2 * 1024 * 1024:
            return []

        content = path.read_text(
            encoding="utf-8",
            errors="ignore"
        )
    except OSError:
        return []

    findings = []

    for label, pattern in SECRET_PATTERNS.items():
        for match in pattern.finditer(content):
            value = match.group(1) if match.lastindex else match.group(0)

            if value.strip().lower() in PLACEHOLDERS:
                continue

            findings.append(label)
            break

    return findings

def main():
    path_findings = []
    content_findings = []

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue

        path_result = inspect_path(path)

        if path_result and path_result != "IGNORADO":
            path_findings.append((path, path_result))

        if inspect_path(path) == "IGNORADO":
            continue

        for rule in inspect_content(path):
            content_findings.append((path, rule))

    print("===== AUDITORIA DE SEGURANÇA =====")

    for path, reason in path_findings:
        print(f"[REVISAR] {reason}: {path.relative_to(ROOT)}")

    for path, rule in content_findings:
        print(f"[SEGREDO POTENCIAL] {rule}: {path.relative_to(ROOT)}")

    total = len(path_findings) + len(content_findings)

    print()
    print("Ficheiros/casos para revisão:", total)

    if total:
        print("Resultado: REVISÃO NECESSÁRIA")
        return 1

    print("Resultado: AUDITORIA APROVADA")
    return 0

if __name__ == "__main__":
    sys.exit(main())
