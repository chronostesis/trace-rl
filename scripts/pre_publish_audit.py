#!/usr/bin/env python3
"""Pre-publish security, hygiene, and integrity audit for trace-rl.

Zero-external-dependency Python 3.10+ gate designed to run both locally
and in CI before publishing releases. Scans the entire repository root
(including this script itself) and exits 0 with PRE_PUBLISH_AUDIT_PASSED
when all checks pass, or 1 with exact file:line diagnostics otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from typing import Iterable
from urllib.parse import unquote


REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB

# Directories skipped during content/text scans (size check skips only .git).
SKIP_TEXT_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "node_modules",
        "site",
        "dist",
        "build",
    }
)

BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".tiff",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".whl",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".pt",
        ".pth",
        ".safetensors",
        ".bin",
        ".npy",
        ".npz",
        ".parquet",
        ".pkl",
        ".pickle",
        ".sqlite",
        ".db",
    }
)

REQUIRED_FILES = (
    "LICENSE",
    "NOTICE",
    "CITATION.cff",
    "pyproject.toml",
    "README.md",
    "README_zh.md",
    "mkdocs.yml",
    "src/trace_rl/__init__.py",
    "src/trace_rl/cli.py",
    "assets/fig1_overview.png",
)

# Forbidden patterns are constructed from fragments so this script does not
# trigger its own audit while still explicitly scanning itself.
_BS = chr(92)
_BS_RE = re.escape(_BS)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    ("OpenAI-style API key", re.compile(r"\bsk" + r"-[A-Za-z0-9]{16,}\b"), True),
    ("GitHub personal access token", re.compile(r"\bghp" + r"_[A-Za-z0-9]{20,}\b"), True),
    ("AWS access key ID", re.compile(r"\bAK" + r"IA[0-9A-Z]{16}\b"), True),
    ("Internal API key env var", re.compile(r"\bSPRE" + r"_API_KEY\b"), False),
    ("Sensitive config filename reference", re.compile(r"(?i)\bconfig" + r"\.toml\b"), False),
    ("Sensitive launcher filename reference", re.compile(r"(?i)\bclaude" + r"\.cmd\b"), False),
    ("Internal compute host mention", re.compile(r"(?i)\bgpu" + r"hub\b"), False),
    (
        "Private key header",
        re.compile("-----" + "BEGIN " + r"(?:[A-Z0-9]+ )?PRIVATE KEY" + "-----"),
        True,
    ),
)

FORBIDDEN_FILENAMES: tuple[str, ...] = (
    "config" + ".toml",
    "claude" + ".cmd",
    ".env",
    "id_rsa",
    "id_ed25519",
)

FORBIDDEN_FILE_SUFFIXES: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
)

LOCAL_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Windows drive path",
        re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:" + _BS_RE + r"(?:[A-Za-z0-9_.\s]|" + _BS_RE + r")"),
    ),
    ("Local workspace path", re.compile("/workspace" + "/PHASE")),
    ("Local home path", re.compile("/home" + "/pb" + "w")),
    ("WSL D-drive mount path", re.compile("/mnt" + "/d/")),
    ("WSL C-drive mount path", re.compile("/mnt" + "/c/")),
)

PRIVATE_IP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Private IP (192.168.x.x)", re.compile(r"(?<![\d.])192" + r"\.168\.(\d{1,3})\.(\d{1,3})(?![\d.])")),
    ("Private IP (10.x.x.x)", re.compile(r"(?<![\d.vV])10" + r"\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})(?![\d.])")),
    (
        "Private IP (172.16-31.x.x)",
        re.compile(r"(?<![\d.])172\.(1[6-9]|2\d|3[01])\.(\d{1,3})\.(\d{1,3})(?![\d.])"),
    ),
)

PRIVATE_USERNAME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Private username reference", re.compile(r"(?i)\b" + "pb" + "w" + r"\b")),
    ("Private username reference", re.compile(r"(?i)\b" + "cx" + "mb" + r"\b")),
)

INTERNAL_JOB_ID_PATTERN = re.compile("#" + r"(?:4|7|8|9)\d{3}\b")
HEX_COLOR_ATTR_BEFORE = re.compile(
    r"(?i)(?:fill|stroke|stop-color|flood-color|lighting-color|background-color|border-color|background|color)\s*[:=]\s*['\"]?$"
)

TB_NAME_PATTERN = re.compile(r"(?i)terminal[_-]?bench")
TB_ARTIFACT_PATTERN = re.compile(
    r"(?i)(?:hidden|solution|solve\.sh|test_outputs?|oracle|grader|rubric|gold|answer|secret|eval_data|benchmark_data|tasks?)"
)

FENCE_PATTERN = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE_CODE_PATTERN = re.compile(r"`[^`\n]+`")
MD_LINK_PATTERN = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
SKIP_LINK_PREFIXES = (
    "http://",
    "https://",
    "mailto:",
    "tel:",
    "data:",
    "javascript:",
    "ftp://",
)


@dataclass(frozen=True)
class Finding:
    path: str
    line: int | None
    message: str

    def format(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line is not None else self.path
        return f"  - {loc}: {self.message}"


@dataclass
class CheckResult:
    name: str
    findings: list[Finding]

    @property
    def passed(self) -> bool:
        return not self.findings


def rel_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def iter_all_files(root: Path) -> Iterable[Path]:
    """Yield every file under root outside .git."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        base = Path(dirpath)
        for filename in sorted(filenames):
            yield base / filename


def iter_text_scan_files(root: Path) -> Iterable[Path]:
    """Yield every non-binary file under root (skipping VCS/cache/build dirs)."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_TEXT_DIRS and not d.endswith(".egg-info")
        )
        base = Path(dirpath)
        for filename in sorted(filenames):
            path = base / filename
            if is_binary_file(path):
                continue
            yield path


def is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with path.open("rb") as fh:
            chunk = fh.read(8192)
    except OSError:
        return True
    return b"\x00" in chunk


def read_text_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def redact(token: str) -> str:
    if len(token) <= 6:
        return "***"
    return f"{token[:4]}***{token[-2:]}"


def valid_octets(groups: tuple[str, ...]) -> bool:
    return all(0 <= int(g) <= 255 for g in groups)


def is_svg_hex_color(path: Path, line: str, start: int) -> bool:
    """Return True if a #xxxx match appears in an SVG/CSS color attribute context."""
    prefix = line[:start]
    if HEX_COLOR_ATTR_BEFORE.search(prefix):
        return True
    if path.suffix.lower() == ".svg":
        # Also tolerate bare 4-digit hex color tokens inside style attributes or XML quotes.
        if start > 0 and line[start - 1] in ("'", '"', ":") and (
            start + 5 <= len(line) and (start + 5 == len(line) or line[start + 5] in ("'", '"', ";", " ", ")"))
        ):
            return True
    return False


def check_secrets(root: Path, text_files: list[Path]) -> CheckResult:
    findings: list[Finding] = []

    for path in iter_all_files(root):
        rel = rel_posix(path, root)
        lower_name = path.name.lower()
        if lower_name in FORBIDDEN_FILENAMES or lower_name.endswith(FORBIDDEN_FILE_SUFFIXES):
            findings.append(Finding(rel, None, f"Forbidden secret/config filename '{path.name}'"))

    for path in text_files:
        rel = rel_posix(path, root)
        for lineno, line in enumerate(read_text_lines(path), start=1):
            for label, pattern, should_redact in SECRET_PATTERNS:
                for match in pattern.finditer(line):
                    detail = redact(match.group(0)) if should_redact else match.group(0)
                    findings.append(Finding(rel, lineno, f"{label}: {detail}"))

    return CheckResult("Secrets & credentials", findings)


def check_local_paths(root: Path, text_files: list[Path]) -> CheckResult:
    findings: list[Finding] = []
    for path in text_files:
        rel = rel_posix(path, root)
        for lineno, line in enumerate(read_text_lines(path), start=1):
            for label, pattern in LOCAL_PATH_PATTERNS:
                for match in pattern.finditer(line):
                    findings.append(Finding(rel, lineno, f"{label}: {match.group(0)!r}"))
    return CheckResult("Local/private paths", findings)


def check_private_ips_and_usernames(root: Path, text_files: list[Path]) -> CheckResult:
    findings: list[Finding] = []
    for path in text_files:
        rel = rel_posix(path, root)
        for lineno, line in enumerate(read_text_lines(path), start=1):
            for label, pattern in PRIVATE_IP_PATTERNS:
                for match in pattern.finditer(line):
                    if valid_octets(match.groups()):
                        findings.append(Finding(rel, lineno, f"{label}: {match.group(0)}"))
            for label, pattern in PRIVATE_USERNAME_PATTERNS:
                for match in pattern.finditer(line):
                    findings.append(Finding(rel, lineno, f"{label}: {match.group(0)!r}"))
    return CheckResult("Private IPs & usernames", findings)


def check_internal_job_ids(root: Path, text_files: list[Path]) -> CheckResult:
    findings: list[Finding] = []
    for path in text_files:
        rel = rel_posix(path, root)
        for lineno, line in enumerate(read_text_lines(path), start=1):
            for match in INTERNAL_JOB_ID_PATTERN.finditer(line):
                if is_svg_hex_color(path, line, match.start()):
                    continue
                findings.append(Finding(rel, lineno, f"Internal job ID: {match.group(0)}"))
    return CheckResult("Internal job IDs", findings)


def check_tb_isolation_and_size(root: Path) -> CheckResult:
    findings: list[Finding] = []
    for path in iter_all_files(root):
        rel = rel_posix(path, root)
        if TB_NAME_PATTERN.search(rel) and TB_ARTIFACT_PATTERN.search(rel):
            findings.append(
                Finding(rel, None, "Possible Terminal-Bench hidden test/solution artifact")
            )
        try:
            size = path.stat().st_size
        except OSError as exc:
            findings.append(Finding(rel, None, f"Unable to stat file: {exc}"))
            continue
        if size > MAX_FILE_BYTES:
            mb = size / (1024 * 1024)
            findings.append(Finding(rel, None, f"File exceeds 2 MB limit ({mb:.2f} MB)"))
    return CheckResult("Terminal-Bench isolation & file sizes", findings)


def _strip_link_target(raw: str) -> str:
    target = raw.strip()
    if target.startswith("<") and ">" in target:
        return target[1 : target.index(">")].strip()
    # Drop optional title, e.g. path/to/file.md "Title"
    parts = target.split(maxsplit=1)
    return parts[0] if parts else ""


def _resolve_md_target(md_file: Path, target: str, root: Path) -> bool:
    clean = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not clean:
        return True
    if clean.startswith("/"):
        rel_clean = clean.lstrip("/")
        candidates = [root / rel_clean]
        if (root / "docs").is_dir():
            candidates.append(root / "docs" / rel_clean)
    else:
        candidates = [md_file.parent / clean]

    for cand in candidates:
        resolved = cand.resolve(strict=False)
        if resolved.is_file() or resolved.is_dir():
            return True
    return False


def check_markdown_links(root: Path) -> CheckResult:
    findings: list[Finding] = []
    md_files: list[Path] = []
    for name in ("README.md", "README_zh.md"):
        p = root / name
        if p.is_file():
            md_files.append(p)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        md_files.extend(sorted(docs_dir.rglob("*.md")))

    for md_file in md_files:
        rel = rel_posix(md_file, root)
        in_fence = False
        fence_char = ""
        fence_len = 0

        for lineno, line in enumerate(read_text_lines(md_file), start=1):
            fence_match = FENCE_PATTERN.match(line)
            if fence_match:
                marker = fence_match.group(1)
                if not in_fence:
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                elif marker[0] == fence_char and len(marker) >= fence_len:
                    in_fence = False
                continue

            if in_fence:
                continue

            scrubbed = INLINE_CODE_PATTERN.sub("", line)
            for match in MD_LINK_PATTERN.finditer(scrubbed):
                target = _strip_link_target(match.group(1))
                if not target or target.startswith("#"):
                    continue
                lower_target = target.lower()
                if lower_target.startswith(SKIP_LINK_PREFIXES):
                    continue
                if "{{" in target or "}}" in target:
                    continue
                if not _resolve_md_target(md_file, target, root):
                    findings.append(Finding(rel, lineno, f"Broken relative link: '{target}'"))

    return CheckResult("Relative Markdown links", findings)


def check_notebook(root: Path) -> CheckResult:
    findings: list[Finding] = []
    nb_path = root / "examples" / "colab_quickstart.ipynb"
    rel = "examples/colab_quickstart.ipynb"

    if not nb_path.is_file():
        findings.append(Finding(rel, None, "Notebook file is missing"))
        return CheckResult("Notebook JSON validity", findings)

    try:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        findings.append(Finding(rel, None, f"Invalid JSON notebook: {exc}"))
        return CheckResult("Notebook JSON validity", findings)

    if not isinstance(data, dict):
        findings.append(Finding(rel, None, "Notebook root must be a JSON object"))
        return CheckResult("Notebook JSON validity", findings)

    if data.get("nbformat") != 4:
        findings.append(Finding(rel, None, f"Expected nbformat == 4, got {data.get('nbformat')!r}"))

    cells = data.get("cells")
    if not isinstance(cells, list):
        findings.append(Finding(rel, None, "Expected 'cells' to be a JSON list"))
    else:
        for idx, cell in enumerate(cells):
            if not isinstance(cell, dict) or "cell_type" not in cell or "source" not in cell:
                findings.append(
                    Finding(rel, None, f"Cell {idx} must be an object with 'cell_type' and 'source'")
                )

    return CheckResult("Notebook JSON validity", findings)


def check_required_files(root: Path) -> CheckResult:
    findings: list[Finding] = []
    for rel in REQUIRED_FILES:
        path = root / rel
        if not path.is_file():
            findings.append(Finding(rel, None, "Required release file is missing"))
        elif path.stat().st_size == 0:
            findings.append(Finding(rel, None, "Required release file is empty"))
    return CheckResult("Required release files", findings)


def run_audit(root: Path) -> list[CheckResult]:
    text_files = list(iter_text_scan_files(root))
    return [
        check_secrets(root, text_files),
        check_local_paths(root, text_files),
        check_private_ips_and_usernames(root, text_files),
        check_internal_job_ids(root, text_files),
        check_tb_isolation_and_size(root),
        check_markdown_links(root),
        check_notebook(root),
        check_required_files(root),
    ]


def main() -> int:
    root = REPO_ROOT
    print(f"Running pre-publish audit on: {root.name}")
    results = run_audit(root)

    total_findings = 0
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.name} ({len(result.findings)} finding(s))")
        for finding in result.findings:
            print(finding.format())
        total_findings += len(result.findings)

    print()
    if total_findings == 0:
        print("PRE_PUBLISH_AUDIT_PASSED")
        return 0
    print(f"PRE_PUBLISH_AUDIT_FAILED ({total_findings} finding(s))")
    return 1


if __name__ == "__main__":
    sys.exit(main())
