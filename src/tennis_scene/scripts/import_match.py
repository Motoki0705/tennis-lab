"""Store one match from the cameras' SD cards, inserted one after another.

python -m src.tennis_scene.scripts.import_match
"""

from __future__ import annotations

import sys

from omegaconf import DictConfig

from src.tennis_scene.configuration.card_import import validate_card_import_boundary
from src.utils.hydra import hydra_main, register_boundary_validator

_BOUNDARY = "tennis_scene.card_import"
register_boundary_validator(_BOUNDARY, validate_card_import_boundary)


class _Terminal:
    """Print lines, and keep the progress of one copy on a single line."""

    def __init__(self) -> None:
        self._open_line = False

    def say(self, text: str) -> None:
        if self._open_line:
            print()
            self._open_line = False
        print(text, flush=True)

    def ask(self, question: str) -> str:
        self.say("")
        return input(question)

    def progress(self, text: str) -> None:
        if sys.stdout.isatty():
            print(f"\r{text}", end="", flush=True)
            self._open_line = True


@hydra_main(
    version_base="1.3",
    config_path="../configs",
    config_name="import_match",
    validation_boundary=_BOUNDARY,
)
def main(cfg: DictConfig) -> int:
    """Wait for the cards of every camera and store the match."""
    from src.tennis_scene.card_import.cards import folder_cards, inserted_cards
    from src.tennis_scene.card_import.importer import MatchImporter
    from src.tennis_scene.card_import.windows import WindowsDrives
    from src.tennis_scene.configuration.card_import import parse_card_import_config

    runtime = parse_card_import_config(cfg)
    terminal = _Terminal()
    terminal.say(f"保存先: {runtime.settings.matches_dir}")
    with WindowsDrives() as drives:
        if runtime.folders is None:
            terminal.say(
                "SDカードを1枚ずつ差してください。順番は自由です。カードの中身は変更しません。"
            )
            cards = inserted_cards(drives)
        else:
            cards = folder_cards(runtime.folders, drives)
        try:
            stored = MatchImporter(runtime.settings, terminal).run(cards)
        except (OSError, RuntimeError, ValueError) as error:
            raise SystemExit(f"\n取り込みを中止しました: {error}") from error
        except KeyboardInterrupt:
            raise SystemExit(
                "\n中断しました。同じコマンドで続きから再開できます"
            ) from None
    data_root = runtime.settings.matches_dir.parents[1]
    for layout in stored:
        terminal.say(
            "\n次は同期の確認と区間選びです:\n  .venv/bin/python -m "
            "src.tennis_scene.scripts.human_annotation "
            f"match_id={layout.match_id} paths.data_root={data_root}"
        )
    return 0


if __name__ == "__main__":
    main()
