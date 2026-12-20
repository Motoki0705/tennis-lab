from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from src.tennis_scene.installation_assets import (
    PUBLIC_DOCUMENT_LANGUAGES,
    PublicDocumentLanguage,
    asset_table,
    public_document_language_from_filename,
    sample_asset_table,
)
from src.utils.paths import PROJECT_ROOT

# Other tracked Markdown with either marker is also checked.
REQUIRED_ASSET_TABLE_DOCUMENTS = (
    # Add one consumer per line; each required document must contain both tables.
    "README.md",
    "README.ja.md",
    "README.zh-CN.md",
    "docs/installation/README.md",
    "docs/installation/README.ja.md",
    "docs/installation/README.zh-CN.md",
)
TABLE_RENDERERS = {
    "checkpoint-assets": asset_table,
    "sample-assets": sample_asset_table,
}


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _table_block(marker: str, table: str) -> str:
    return f"<!-- {marker}:start -->\n{table}\n<!-- {marker}:end -->"


def _assert_markdown_asset_tables(
    root: Path, required_documents: tuple[str, ...]
) -> None:
    tracked = _git(root, "ls-files", "-z", "--", "*.md").split("\0")
    tracked = [filename for filename in tracked if filename]
    problems = [
        f"{filename}: required asset-table document is not tracked Markdown"
        for filename in sorted(set(required_documents) - set(tracked))
    ]
    for filename in tracked:
        path = root / filename
        if not path.is_file():
            problems.append(f"{filename}: tracked Markdown file is missing")
            continue
        document = path.read_text(encoding="utf-8")
        consumed_tables = {
            marker: render
            for marker, render in TABLE_RENDERERS.items()
            if filename in required_documents
            or f"<!-- {marker}:start -->" in document
            or f"<!-- {marker}:end -->" in document
        }
        if not consumed_tables:
            continue
        try:
            language = public_document_language_from_filename(filename)
        except ValueError as error:
            problems.append(f"{filename}: {error}")
            continue
        for marker, render in consumed_tables.items():
            start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
            expected = _table_block(marker, render(language))
            if document.count(start) != 1 or document.count(end) != 1:
                problems.append(
                    f"{filename}: expected exactly one start/end pair for {marker}.\n"
                    f"Paste this expected block:\n{expected}"
                )
                continue
            actual = document[document.index(start) : document.index(end) + len(end)]
            if actual != expected:
                problems.append(
                    f"{filename}: {marker} differs from the {language} catalog.\n"
                    f"Paste this expected block:\n{expected}"
                )
    if problems:
        # Preserve the generated Markdown verbatim for copying into each file.
        raise AssertionError("\n\n".join(problems))


def test_tracked_markdown_asset_tables_match_authoritative_catalogs() -> None:
    _assert_markdown_asset_tables(PROJECT_ROOT, REQUIRED_ASSET_TABLE_DOCUMENTS)


@pytest.fixture
def markdown_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "--quiet")
    return tmp_path


def _write_tracked_document(root: Path, filename: str, content: str) -> None:
    path = root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    _git(root, "add", "--", filename)


@pytest.mark.parametrize(
    ("filename", "language"),
    [
        ("README.md", "en"),
        ("nested/README.ja.md", "ja"),
        ("nested/README.zh-CN.md", "zh-CN"),
        ("nested/notes.md", "en"),
    ],
)
def test_markdown_check_discovers_consumers_and_uses_filename_language(
    markdown_repo: Path,
    filename: str,
    language: PublicDocumentLanguage,
) -> None:
    blocks = "\n\n".join(
        _table_block(marker, render(language))
        for marker, render in TABLE_RENDERERS.items()
    )
    _write_tracked_document(markdown_repo, filename, blocks)
    _assert_markdown_asset_tables(markdown_repo, (filename,))


@pytest.mark.parametrize("language", PUBLIC_DOCUMENT_LANGUAGES)
@pytest.mark.parametrize("marker", TABLE_RENDERERS)
def test_markdown_check_also_checks_optional_consumers_with_one_table(
    markdown_repo: Path, marker: str, language: PublicDocumentLanguage
) -> None:
    _write_tracked_document(
        markdown_repo,
        f"nested/notes{PUBLIC_DOCUMENT_LANGUAGES[language].suffix}",
        _table_block(marker, TABLE_RENDERERS[marker](language)),
    )
    _assert_markdown_asset_tables(markdown_repo, ())


def test_markdown_check_ignores_unrelated_markdown_suffixes(
    markdown_repo: Path,
) -> None:
    _write_tracked_document(
        markdown_repo, ".github/agents/example.agent.md", "# No asset tables"
    )
    _assert_markdown_asset_tables(markdown_repo, ())


@pytest.mark.parametrize(
    ("filename", "language"),
    [("extra.md", "en"), ("extra.ja.md", "ja"), ("extra.zh-CN.md", "zh-CN")],
)
def test_markdown_check_reports_modified_rows_and_pasteable_expected_blocks(
    markdown_repo: Path,
    filename: str,
    language: PublicDocumentLanguage,
) -> None:
    expected = _table_block("sample-assets", sample_asset_table(language))
    _write_tracked_document(
        markdown_repo, filename, expected.replace("CC BY-NC-ND 4.0", "wrong terms", 1)
    )
    with pytest.raises(AssertionError) as error:
        _assert_markdown_asset_tables(markdown_repo, ())
    assert filename in str(error.value)
    assert expected in str(error.value)


@pytest.mark.parametrize("filename", ("README.zh.md", "README.zh-TW.md"))
def test_markdown_check_reports_unknown_language_suffixes(
    markdown_repo: Path, filename: str
) -> None:
    _write_tracked_document(
        markdown_repo, filename, _table_block("checkpoint-assets", asset_table("en"))
    )
    with pytest.raises(
        AssertionError, match="Unsupported public document suffix"
    ) as error:
        _assert_markdown_asset_tables(markdown_repo, ())
    assert filename in str(error.value)


def test_markdown_check_reports_all_stale_tracked_files_and_ignores_untracked_files(
    markdown_repo: Path,
) -> None:
    for filename in ("first.md", "nested/second.md"):
        _write_tracked_document(
            markdown_repo,
            filename,
            "<!-- checkpoint-assets:start -->\nstale\n<!-- checkpoint-assets:end -->",
        )
    (markdown_repo / "untracked.md").write_text(
        "<!-- sample-assets:start -->", encoding="utf-8"
    )
    with pytest.raises(AssertionError) as error:
        _assert_markdown_asset_tables(markdown_repo, ())
    message = str(error.value)
    assert "first.md" in message and "nested/second.md" in message
    assert "untracked.md" not in message


@pytest.mark.parametrize("marker", TABLE_RENDERERS)
@pytest.mark.parametrize(
    "fault", ["missing-start", "missing-end", "reversed", "duplicate"]
)
def test_markdown_check_rejects_incomplete_or_ambiguous_markers(
    markdown_repo: Path, marker: str, fault: str
) -> None:
    expected = _table_block(marker, TABLE_RENDERERS[marker]("en"))
    start, end = f"<!-- {marker}:start -->", f"<!-- {marker}:end -->"
    broken = {
        "missing-start": expected.replace(start, ""),
        "missing-end": expected.replace(end, ""),
        "reversed": f"{end}\n{start}",
        "duplicate": f"{expected}\n{expected}",
    }[fault]
    _write_tracked_document(markdown_repo, "broken.md", broken)
    with pytest.raises(AssertionError) as error:
        _assert_markdown_asset_tables(markdown_repo, ())
    assert expected in str(error.value)


@pytest.mark.parametrize("fault", ["absent", "untracked", "no-markers", "one-table"])
@pytest.mark.parametrize("language", PUBLIC_DOCUMENT_LANGUAGES)
def test_markdown_check_requires_tracked_consumers_with_both_tables(
    markdown_repo: Path, fault: str, language: PublicDocumentLanguage
) -> None:
    filename = f"required{PUBLIC_DOCUMENT_LANGUAGES[language].suffix}"
    if fault == "untracked":
        (markdown_repo / filename).write_text("# Guide", encoding="utf-8")
    elif fault == "no-markers":
        _write_tracked_document(markdown_repo, filename, "# Guide")
    elif fault == "one-table":
        _write_tracked_document(
            markdown_repo,
            filename,
            _table_block("checkpoint-assets", asset_table(language)),
        )
    with pytest.raises(AssertionError, match=re.escape(filename)):
        _assert_markdown_asset_tables(markdown_repo, (filename,))
