"""Export and verify a sanitized public repository tree without private plans or secrets."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

_EXCLUDED_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
        "public_submission",
    }
)

_EXCLUDED_REL_PREFIXES = (
    "docs/superpowers",
    "docs/INTERVIEW_PREP.md",
    "DEMO_SCRIPT.md",
    "docs/DEMO_SCRIPT.md",
    ".streamlit/secrets.toml",
)

_PERSONAL_PATH_RE = re.compile(
    r"(?:C:[\\/]+Users[\\/]+|\.gemini[\\/]+antigravity|Joveo_Talent_Agent_Assessment\.pdf)",
    re.IGNORECASE,
)
_REAL_GEMINI_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{25,}")


def is_excluded_relpath(rel_posix: str) -> bool:
    """Return True if a relative POSIX path belongs only in private dev workspace."""
    parts = [p for p in rel_posix.split("/") if p]
    if not parts:
        return False
    if any(p in _EXCLUDED_DIR_NAMES or p.endswith(".egg-info") for p in parts):
        return True
    name = parts[-1]
    upper_name = name.upper()
    if (
        name.endswith(".pdf")
        or name.endswith(".log")
        or name == "secrets.toml"
        or name.endswith(".secrets.toml")
        or "INTERVIEW_PREP" in upper_name
        or "DEMO_SCRIPT" in upper_name
    ):
        return True
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    for prefix in _EXCLUDED_REL_PREFIXES:
        if rel_posix == prefix or rel_posix.startswith(prefix + "/"):
            return True
    return False


def _remove_readonly(func: object, path: str, _exc: BaseException) -> None:
    try:
        os.chmod(path, stat.S_IWRITE)
    except OSError:
        pass
    if callable(func):
        func(path)


def _force_rmtree(target_root: Path) -> None:
    if sys.version_info >= (3, 12):
        shutil.rmtree(target_root, onexc=_remove_readonly)
    else:
        shutil.rmtree(target_root, onerror=lambda f, p, ei: _remove_readonly(f, p, ei[1]))


def export_public_tree(*, source_root: Path, target_root: Path) -> dict[str, int]:
    """Copy only public-safe files from source_root into a clean target_root directory."""
    if target_root.exists():
        _force_rmtree(target_root)
    target_root.mkdir(parents=True, exist_ok=True)

    copied = 0
    for path in sorted(source_root.rglob("*")):
        rel_posix = path.relative_to(source_root).as_posix()
        if is_excluded_relpath(rel_posix):
            continue
        dest = target_root / Path(*rel_posix.split("/"))
        if path.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        copied += 1

    return {"file_count": copied}


def audit_public_directory(public_root: Path) -> list[str]:
    """Verify no excluded files, personal paths, or real secret tokens appear in public_root."""
    findings: list[str] = []
    for path in sorted(public_root.rglob("*")):
        rel_posix = path.relative_to(public_root).as_posix()
        if rel_posix == ".git" or rel_posix.startswith(".git/"):
            continue
        if is_excluded_relpath(rel_posix):
            findings.append(f"Excluded file present in public tree: {rel_posix}")
            continue
        if path.is_dir() or rel_posix == "uv.lock":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if rel_posix != "scripts/prepare_public_submission.py" and _PERSONAL_PATH_RE.search(text):
            findings.append(f"Local machine or confidential document reference in {rel_posix}")
        if not rel_posix.startswith("tests/") and _REAL_GEMINI_KEY_RE.search(text):
            findings.append(f"Potential Google/Gemini API key literal in {rel_posix}")
    return findings


def _run_git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def audit_git_history(repo_root: Path) -> list[str]:
    """Verify every commit and object across the repo's Git history excludes private/secret paths."""
    findings: list[str] = []
    revs = _run_git(repo_root, "rev-list", "--all").splitlines()
    if len(revs) > 1:
        findings.append(f"Expected sanitized single-commit history, found {len(revs)} commits.")
    raw_paths = _run_git(repo_root, "log", "--all", "--name-only", "--pretty=format:").splitlines()
    for p in sorted({line.strip() for line in raw_paths if line.strip()}):
        if is_excluded_relpath(p):
            findings.append(f"Excluded path found in Git history: {p}")
    return findings


def materialize_clean_repo(
    *,
    source_root: Path,
    target_dir: Path,
    commit_message: str = "Initial public release: TalentScout",
) -> list[str]:
    """Create a standalone single-commit Git repository from sanitized public files."""
    export_public_tree(source_root=source_root, target_root=target_dir)
    findings = audit_public_directory(target_dir)
    if findings:
        raise ValueError("Public audit failed:\n" + "\n".join(findings))
    _run_git(target_dir, "init", "-b", "main")
    _run_git(target_dir, "add", "-A")
    try:
        has_name = bool(_run_git(target_dir, "config", "user.name"))
    except subprocess.CalledProcessError:
        has_name = False
    try:
        has_email = bool(_run_git(target_dir, "config", "user.email"))
    except subprocess.CalledProcessError:
        has_email = False
    if has_name and has_email:
        _run_git(target_dir, "commit", "-m", commit_message)
    else:
        _run_git(
            target_dir,
            "-c",
            "user.name=TalentScout Release",
            "-c",
            "user.email=noreply@example.com",
            "commit",
            "-m",
            commit_message,
        )
    history_findings = audit_git_history(target_dir)
    if history_findings:
        raise ValueError("Public Git history audit failed:\n" + "\n".join(history_findings))
    tracked = _run_git(target_dir, "ls-files").splitlines()
    return tracked


def update_orphan_branch(
    *,
    source_root: Path,
    branch_name: str = "public",
    commit_message: str = "Initial public release: TalentScout",
) -> dict[str, object]:
    """Create or replace an isolated zero-history orphan branch in source_root without modifying master."""
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        tracked = materialize_clean_repo(
            source_root=source_root,
            target_dir=stage,
            commit_message=commit_message,
        )
        _run_git(source_root, "fetch", str(stage), f"+refs/heads/main:refs/heads/{branch_name}")
        commit_sha = _run_git(source_root, "rev-parse", branch_name)
        rev_count = int(_run_git(source_root, "rev-list", "--count", branch_name))
        return {
            "branch": branch_name,
            "commit": commit_sha,
            "commit_count": rev_count,
            "tracked_files": len(tracked),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare and audit sanitized public repository exports."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional target directory to materialize a fresh standalone public git repo.",
    )
    parser.add_argument(
        "--orphan-branch",
        type=str,
        default=None,
        help="Optional local orphan branch name to update cleanly without altering current branch.",
    )
    args = parser.parse_args(argv)
    source_root = Path(__file__).resolve().parents[1]

    if args.output_dir is not None:
        tracked = materialize_clean_repo(source_root=source_root, target_dir=args.output_dir)
        print(f"Materialized sanitized public repository at {args.output_dir} ({len(tracked)} files).")
    elif args.orphan_branch:
        info = update_orphan_branch(source_root=source_root, branch_name=args.orphan_branch)
        print(f"Updated orphan branch '{info['branch']}' at {info['commit']} ({info['tracked_files']} files, commits={info['commit_count']}).")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp) / "audit"
            stats = export_public_tree(source_root=source_root, target_root=stage)
            findings = audit_public_directory(stage)
            if findings:
                for f in findings:
                    print(f"[AUDIT FAIL] {f}")
                return 1
            print(f"Public audit passed cleanly ({stats['file_count']} files).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
