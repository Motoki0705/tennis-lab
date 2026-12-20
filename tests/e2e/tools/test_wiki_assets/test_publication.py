from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from tests.support.wiki_publication import ASSET
from tools.wiki_assets.__main__ import main
from tools.wiki_assets.markdown import verify_markdown
from tools.wiki_assets.publication import (
    MAX_ASSET_BYTES,
)


@pytest.mark.parametrize(
    "template",
    [
        "![Preview]({asset})",
        "[PNG file]({asset})",
        '<img src="{asset}" alt="Preview">',
        '<picture><source srcset="{asset} 2x"><img src="https://example.org/cover.png" alt="Preview"></picture>',
    ],
)
def test_direct_png_is_inspected_for_all_reference_styles(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], template: str
) -> None:
    asset = ASSET.replace(".svg", ".png")
    png = tmp_path / asset
    png.parent.mkdir(parents=True)
    page = tmp_path / "PNG.md"
    page.write_text(template.format(asset=asset) + "\n")
    Image.new("RGB", (12, 12), "white").save(png)
    assert verify_markdown(page) == {png}
    assert main(["verify", "--wiki-page", str(page)]) == 0
    png.write_bytes(b"corrupt PNG")
    assert main(["verify", "--wiki-page", str(page)]) == 1
    assert "invalid PNG signature" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("RGBA", "expected 8-bit RGB PNG"),
        ("bytes", "invalid asset size"),
        ("dimensions", "invalid PNG dimensions"),
        ("text", "unexpected PNG chunk"),
    ],
)
def test_direct_png_rejects_unpublishable_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: str, message: str
) -> None:
    asset = ASSET.replace(".svg", ".png")
    png = tmp_path / asset
    png.parent.mkdir(parents=True)
    page = tmp_path / "PNG.md"
    page.write_text(f"![Preview]({asset})\n")
    metadata = PngImagePlugin.PngInfo()
    if damage == "text":
        metadata.add_text("Comment", "Example metadata")
    size = (4097, 12) if damage == "dimensions" else (12, 12)
    Image.new("RGBA" if damage == "RGBA" else "RGB", size, "white").save(
        png, pnginfo=metadata
    )
    if damage == "bytes":
        with png.open("ab") as file:
            file.truncate(MAX_ASSET_BYTES + 1)
    assert main(["verify", "--wiki-page", str(page)]) == 1
    assert message in capsys.readouterr().err
