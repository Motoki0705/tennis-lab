# PR #2769 の最新 `origin/main` 取り込み・マージ競合解消指示

先行していた PR #2767 (`#2758` S1) と PR #2768 (`#2760` S4) が `main` へマージされたため、PR #2769（`codex/parent-2748-issue-2759-primary`）で以下3ファイルにマージ競合が発生し、GitHub Actions CI が起動できない状態（`CONFLICTING`）になっています：
- `src/tennis_scene/analytics/README.md`
- `src/tennis_scene/analytics/__main__.py`
- `src/utils/configuration/inventory.py`

## 作業内容
1. `git fetch origin` の上、最新 `origin/main`（PR #2768 マージ済み `662a549fb217ee8198eee596f79f288960f32957` 以降）を現在のブランチ `codex/parent-2748-issue-2759-primary` へマージ（`git merge origin/main`）し、3ファイルの競合を S1 (`ingest`[local path]`audit`)・S4 (`geometry`)・S2 (`hitter`) のすべてが共存・動作するよう綺麗に解消してください。
   - **重要**: `src/utils/configuration/inventory.py` には S1・S4・S2 のすべての CLI 入口が漏れなく登録されていることを確認してください。
   - 既存の独立確認 GT（`visual_ground_truth.csv`・`visual_audit.json`）や評価結果は改変しないこと。
2. 共有 `.venv` 自体は変更せず、ロック固定追加依存を一時ディレクトリから参照し、以下を検証してください：
   - 設定監査・契約テスト: `.venv/bin/python -m pytest -n 0 tests/unit/utils/configuration/test_audit.py tests/unit/utils/configuration/test_contracts.py`
   - analytics & ball_events ユニットテスト: `PYTHONPATH=<deps> .venv/bin/python -m pytest -n 0 tests/unit/tennis_scene/analytics tests/unit/tennis_scene/ball_events`
   - PostgreSQL 結合テスト（専用ポート `POSTGRES_PORT=15459 docker compose -p tennis-analytics-2759 up -d --wait`、Alembic は最新 `0002` リビジョンまで適用されることを確認、完了後に Compose 停止）:
     `PYTHONPATH=<deps> CI_REQUIRE_POSTGRES=1 .venv/bin/python -m pytest -n 0 -m postgres tests/integration/tennis_scene/analytics`
   - ナレッジ検証: `.venv/bin/python .agents/skills/knowledge-control/scripts/kg_validate.py --check-summary --base-ref origin/main`
   - pre-commit（Ruff・mypy `--follow-imports=skip`）
3. 同一ブランチ `codex/parent-2748-issue-2759-primary` へ commit・push し、PR #2769 が `MERGEABLE` かつ CI 起動したことを確認の上、新 HEAD SHA と検証結果を報告して、PR CI 完了前に `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}` を返してください。
