"""Keep localized asset tables in every tracked Markdown consumer authoritative."""

from __future__ import annotations

import hashlib
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import cast, get_args
from urllib.parse import unquote, urlsplit

import pytest

from src.tennis_scene import installation_assets
from src.tennis_scene.installation_assets import (
    INSTALLATION_ASSETS,
    PUBLIC_DOCUMENT_LANGUAGES,
    InstallationAsset,
    PublicDocumentLanguage,
    asset_table,
    public_document_language_from_filename,
    sample_asset_table,
)
from src.utils.paths import PROJECT_ROOT
from src.utils.sample_dataset import DATASET_REPO, PUBLISHED_FILES, PublishedSampleFile
from tests.support.documents import assert_local_links, assert_sections, links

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
INSTALLATION_GUIDE_DOCUMENTS = tuple(
    f"docs/installation/README{locale.suffix}"
    for locale in PUBLIC_DOCUMENT_LANGUAGES.values()
)
ANCHOR = re.compile(r'<a id="([^"]+)"></a>')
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


@pytest.mark.parametrize(
    ("language", "header", "source_label"),
    [
        (
            "en",
            "| Asset | Destination (relative to `ckpt/`) | Source | License / terms |",
            "Source",
        ),
        (
            "ja",
            "| 資産 | 配置先（`ckpt/`相対） | 入手先 | ライセンス・条件 |",
            "配布元",
        ),
        (
            "zh-CN",
            "| 资产 | 保存位置（相对于 `ckpt/`） | 下载来源 | 许可证 / 条款 |",
            "下载来源",
        ),
    ],
)
def test_checkpoint_table_has_all_assets_and_localized_terms_without_hashes(
    language: PublicDocumentLanguage,
    header: str,
    source_label: str,
) -> None:
    table = asset_table(language)
    lines = table.splitlines()
    assert lines[0] == header
    assert len(lines) == len(INSTALLATION_ASSETS) + 2
    assert all(len(line.split("|")) == 6 for line in lines)
    for asset, line in zip(INSTALLATION_ASSETS, lines[2:], strict=True):
        terms = {
            "en": asset.license_en,
            "ja": asset.license_ja,
            "zh-CN": asset.license_zh_cn,
        }[language]
        assert f"| {asset.name} | `{asset.filename}` |" in line
        assert f"[{source_label}]({asset.source})" in line
        assert line.endswith(f"| {terms} |")
    assert "SHA" not in table
    assert re.search(r"[0-9a-f]{64}", table) is None
    if language == "en":
        assert re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", table) is None


def test_license_footnotes_identify_the_same_assets_in_all_languages() -> None:
    marked_assets = []
    for asset in INSTALLATION_ASSETS:
        assert ("¹" in asset.license_en) == ("¹" in asset.license_ja)
        assert ("¹" in asset.license_en) == ("¹" in asset.license_zh_cn)
        if "¹" in asset.license_en:
            marked_assets.append(asset.name)
    assert marked_assets == ["detector", "vitpose", "hmr2", "tracking_encoder"]


@pytest.mark.parametrize(
    ("language", "header", "source_label"),
    [
        ("en", "| Destination | Source / terms |", "Published dataset"),
        ("ja", "| 配置先 | 入手先・条件 |", "公開Dataset"),
        ("zh-CN", "| 保存位置 | 下载来源 / 条款 |", "公开数据集"),
    ],
)
def test_sample_table_uses_the_acquisition_manifest_without_hashes(
    language: PublicDocumentLanguage,
    header: str,
    source_label: str,
) -> None:
    table = sample_asset_table(language)
    lines = table.splitlines()
    assert lines[0] == header
    assert len(lines) == len(PUBLISHED_FILES) + 2
    assert all(len(line.split("|")) == 4 for line in lines)
    for sample, line in zip(PUBLISHED_FILES, lines[2:], strict=True):
        assert f"`data/samples/{sample.filename}`" in line
        assert (
            f"[{source_label}](https://huggingface.co/datasets/{DATASET_REPO})" in line
        )
        assert line.endswith("/ CC BY-NC-ND 4.0 |")
    assert "SHA" not in table
    assert re.search(r"[0-9a-f]{64}", table) is None


@pytest.mark.parametrize("language", PUBLIC_DOCUMENT_LANGUAGES)
def test_sample_table_reads_the_manifest_instead_of_a_separate_file_list(
    monkeypatch: pytest.MonkeyPatch,
    language: PublicDocumentLanguage,
) -> None:
    monkeypatch.setattr(
        installation_assets,
        "PUBLISHED_FILES",
        (PublishedSampleFile("added.json", "0" * 64),),
    )
    table = sample_asset_table(language)
    assert "`data/samples/added.json`" in table
    assert "cam0.mp4" not in table
    assert len(table.splitlines()) == 3


@pytest.mark.parametrize("render", TABLE_RENDERERS.values())
@pytest.mark.parametrize("language", ("fr", "zh", "zh-TW", "zh-cn", ""))
def test_table_rejects_unsupported_language(
    render: Callable[[PublicDocumentLanguage], str],
    language: str,
) -> None:
    with pytest.raises(ValueError, match="Unsupported asset table language"):
        render(cast(PublicDocumentLanguage, language))


def test_public_filename_suffixes_cover_every_supported_language() -> None:
    assert set(PUBLIC_DOCUMENT_LANGUAGES) == set(get_args(PublicDocumentLanguage))
    assert len({locale.suffix for locale in PUBLIC_DOCUMENT_LANGUAGES.values()}) == len(
        PUBLIC_DOCUMENT_LANGUAGES
    )


@pytest.mark.parametrize(
    ("filename", "language"),
    [
        ("README.md", "en"),
        ("nested/notes.md", "en"),
        ("nested/README.ja.md", "ja"),
        ("nested/README.zh-CN.md", "zh-CN"),
        ("LICENSES.zh-CN.md", "zh-CN"),
        ("directory.ja/notes.md", "en"),
        ("directory.zh-TW/README.zh-CN.md", "zh-CN"),
    ],
)
@pytest.mark.parametrize("as_path", (False, True))
def test_public_filename_language_uses_only_the_document_suffix(
    filename: str, language: PublicDocumentLanguage, as_path: bool
) -> None:
    value = Path(filename) if as_path else filename
    assert public_document_language_from_filename(value) == language


@pytest.mark.parametrize(
    "filename",
    (
        "README.zh.md",
        "README.zh-TW.md",
        "README.zh-cn.md",
        "README.fr.md",
        "README.en.md",
        "README.ja.zh-CN.md",
        "README.md.bak",
        "README",
    ),
)
def test_public_filename_language_rejects_unknown_suffixes(filename: str) -> None:
    with pytest.raises(ValueError, match="Unsupported public document suffix"):
        public_document_language_from_filename(filename)


def test_tracked_markdown_asset_tables_match_authoritative_catalogs() -> None:
    _assert_markdown_asset_tables(PROJECT_ROOT, REQUIRED_ASSET_TABLE_DOCUMENTS)


@pytest.mark.parametrize("filename", INSTALLATION_GUIDE_DOCUMENTS[1:])
def test_installation_translations_preserve_sections_commands_and_references(
    filename: str,
) -> None:
    english = (PROJECT_ROOT / INSTALLATION_GUIDE_DOCUMENTS[0]).read_text(encoding="utf-8")
    translated = (PROJECT_ROOT / filename).read_text(encoding="utf-8")
    language = public_document_language_from_filename(filename)
    required = {
        "requirements", "clone-and-sync", "dino-cuda-extension", "required-assets",
        "third-party-acquisition", "drive-quota", "verify-gvhmr-weights", "preflight", "run-the-sample", "visualize", "rehearse-clean-install",
    }
    for text in (english, translated):
        assert_sections(text, required, context=filename)
    # Executable commands and generated tables remain authoritative. Natural
    # language numbers, heading levels and inline prose are editorial choices.
    fences = r"^```[^\n]*\n.*?^```"
    assert set(re.findall(fences, english, re.MULTILINE | re.DOTALL)) == set(
        re.findall(fences, translated, re.MULTILINE | re.DOTALL)
    )
    suffix = PUBLIC_DOCUMENT_LANGUAGES[language].suffix
    assert links(english) == {
        target.replace(f"LICENSES{suffix}", "LICENSES.md") for target in links(translated)
    }


@pytest.mark.parametrize("filename", INSTALLATION_GUIDE_DOCUMENTS)
def test_installation_guides_have_language_navigation_and_valid_local_links(
    filename: str,
) -> None:
    document = PROJECT_ROOT / filename
    text = document.read_text(encoding="utf-8")
    introduction = ANCHOR.split(text)[0]
    assert {
        f"README{locale.suffix}" for locale in PUBLIC_DOCUMENT_LANGUAGES.values()
    } <= links(introduction)
    assert re.search(r"[0-9a-fA-F]{64}", text) is None
    language = public_document_language_from_filename(filename)
    license_links = set()
    for target in links(text):
        parsed = urlsplit(target)
        if parsed.scheme or parsed.netloc:
            continue
        destination = document.parent / unquote(parsed.path)
        if destination.name.startswith("LICENSES"):
            assert destination.name == f"LICENSES{PUBLIC_DOCUMENT_LANGUAGES[language].suffix}", target
            license_links.add(parsed.fragment)
    assert license_links == {"code-license-scope", "third-party-weights", "published-artifacts"}
    assert_local_links(document, text)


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


def _asset(filename: str, payload: bytes, *, local: bool = True) -> InstallationAsset:
    return InstallationAsset(filename, filename, hashlib.sha256(payload).hexdigest(),
                             "https://upstream.example/weights", "terms", "terms", "terms", local_acquisition=local)


def test_local_assets_report_the_whole_selection_and_never_replace_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, target = tmp_path / "staged", tmp_path / "checkpoints"
    source.mkdir()
    (source / "good.pth").write_bytes(b"good")
    (source / "corrupt.pth").write_bytes(b"incorrect")
    catalog = (_asset("good.pth", b"good"), _asset("corrupt.pth", b"correct"), _asset("missing.pth", b"new"),
               _asset("public.pth", b"public", local=False))
    monkeypatch.setattr(installation_assets, "INSTALLATION_ASSETS", catalog)

    with pytest.raises(ValueError, match="SHA-256 mismatch") as failure:
        installation_assets.install_local_assets(target, source)
    assert "missing.pth →" in str(failure.value) and "https://upstream.example/weights" in str(failure.value)
    assert "#third-party-acquisition" in str(failure.value) and "public.pth" not in str(failure.value)
    assert not target.exists()

    (source / "corrupt.pth").write_bytes(b"correct")
    (source / "missing.pth").write_bytes(b"new")
    copied = installation_assets.install_local_assets(target, source)
    assert len(copied) == 3 and copied[0]["sha256"] == hashlib.sha256(b"good").hexdigest()
    inode = (target / "good.pth").stat().st_ino
    assert inode != (source / "good.pth").stat().st_ino
    assert installation_assets.install_local_assets(target, None) == []
    assert (target / "good.pth").stat().st_ino == inode

    (target / "good.pth").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        installation_assets.install_local_assets(target, source)
    assert (target / "good.pth").read_bytes() == b"wrong"


def test_local_assets_reject_escaping_destination_and_catalog_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    (source / "weights").mkdir(parents=True)
    target.mkdir()
    (source / "weights/model.pth").write_bytes(b"model")
    (target / "weights").symlink_to(source / "weights", target_is_directory=True)
    monkeypatch.setattr(installation_assets, "INSTALLATION_ASSETS", (_asset("weights/model.pth", b"model"),))
    with pytest.raises(ValueError, match="escaping destination"):
        installation_assets.install_local_assets(target, source)
    monkeypatch.setattr(installation_assets, "INSTALLATION_ASSETS", (_asset("../model.pth", b"model"),))
    with pytest.raises(ValueError, match="checkpoint-root relative"):
        installation_assets.install_local_assets(target, source)
