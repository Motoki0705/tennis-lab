# #2789 実装指示（#2756 Phase 5: 利用側境界点検・アーキテクチャ境界検査の強化・README 仕上げと横断検証）

## 目的
親Issue #2756（Tennis Scene 構造整理）の最終フェーズとして、`src/tennis_scene/` 全体の依存境界を最終点検して機械検査に固定し、README を実装と一致させ、#2756 の完了条件を最終 HEAD で横断確認する。Phase 1〜4（PR #2791・#2794・#2803・#2816・#2798・#2861）はすべて main へマージ済み。

## 基準
- この worktree は `origin/main` `d54ff4d55`（Phase 3 の merge commit `f560c43e6` を含む）で作成済み。PR 作成直前に `git fetch origin` し、`origin/main` へ載せ替えてから `--base main` で ready PR を作る。本文は日本語で `Closes #2789` を書く。

## 作業内容
1. **利用側境界の全量点検（AST 走査、実行時 import と型検査用 import を区別して記録）**
   - 対象: `clip_studio/`、`generate_dataset/`、`evaluation/`、`ground_truth/`、`visualization/`、`analytics/`、`preflight.py`、`multiview_pose/`、`multiview_tracking/`、`multiview_scene/`、`scripts/`、`configuration/`、`pipeline/` 各サブパッケージ、`player_identity/`・`player_identity_schema.py`（PR #2786 の SceneResult v5 と明治4カメラの選手同一性注釈版）、`ball_events/`、`motion_alignment/`、`schema.py`、`archive.py`。
   - 確認する規則（違反が残っていれば、#2756 の範囲内で正規の定義元 import へ整理する。互換 re-export・alias・転送 wrapper は禁止）:
     - `pipeline/runtime/` → `pipeline/components/`・`pipeline/recipes/`・UI・CLI（`scripts/`）への依存0件。
     - `pipeline/recipes/` → `pipeline/runtime/` の一方向（runtime から recipes を参照しない）。
     - ライブラリ（`pipeline/`、`analytics/`、`clip_studio/`、`evaluation/`、`visualization/`、`multiview_*`、`configuration/`、`player_identity/`、`ground_truth/`、`generate_dataset/`）→ `scripts/`（CLI 入口）への依存0件。
     - `ground_truth/` → 再構成側（`pipeline/`、`multiview_*`）への依存0件。
     - `configuration/__init__.py` が再 export を持たない（docstring のみ）。`pipeline/components/` 直下に `__init__.py` 以外の `.py` がない。`pipeline/recipes/__init__.py` は docstring のみ。
     - `analytics/` は独立機能 package のまま（`pipeline/runtime`・`pipeline/components`・`pipeline/recipes`・`configuration` への依存がないこと。Phase 0 時点の参照先は `ball_event_labels`・`ball_event_schema`・`ball_events.observations`・`clip_studio`・`generate_dataset.manifest`・`pipeline.storage`）。
     - `player_identity/` と SceneResult v5 の読込経路が、境界規則に沿っているか（違反なら整理案を PR 本文に書き、機能変更が必要なら実装せず親へ報告する）。
     - `clip_studio/` と `generate_dataset/manifest.py` の共有データ契約の向き。
   - 点検結果（規則ごとの検査対象モジュール数・違反数・整理した箇所）を PR 本文に表で書く。
2. **アーキテクチャ境界検査の強化**（`tests/e2e/development/test_architecture_boundaries.py`）
   - Phase 1〜4 で削除した全旧モジュールが削除済み一覧に入っているかを最終監査し、漏れを追加する。
   - 上記の構造規則を機械検査として追加する。規則ごとに「違反を一時的に入れると失敗し、戻すと通る」ことを確認し、PR 本文に記録する。
   - 既存の規則・許可リストを緩めない。例外が必要な場合は理由付きの明示的な許可リストにし、PR 本文に列挙する。
3. **README の最終同期**
   - `src/tennis_scene/README.md`、`src/tennis_scene/pipeline/README.md`、移動・分割の影響を受けたサブモジュール README の構成図・配置表・正規 import・CLI コマンド・参照先を実装と一致させる。同じ事柄を2か所に書かない（置き場所は `.agents/README.md` の住み分けに従う）。`knowledge/` の過去の実験記録は書き換えない。
4. **最終横断検証**
   - 全 CLI 入口（`src/tennis_scene/scripts/` と `python -m` 入口）の `--help`[local path]`src/tennis_scene/configs/*.yaml` 全件の Hydra compose、静的 UI 資産（`clip_studio/web/static`、`visualization/review/static`、`visualization/pose_comparison/index.html`）の解決。
   - 保存済み `SceneResult`（v5 を含む）/ component artifact、frozen V4（`meiji_4cam/benchmarks/multiview-v4/`）、`projects.json` の読込契約。実データが手元にあれば実データで、なければ既存 fixture で確認し、どちらで確認したかを書く。
   - `tests/unit/tennis_scene/`、`tests/unit/utils/configuration/`、`tests/integration/tennis_scene/`、`tests/e2e/tennis_scene/`、`tests/e2e/development/test_architecture_boundaries.py`、`tests/unit/tennis_scene/analytics/` と PostgreSQL 17 結合テスト。
   - 新規ファイルの `git check-ignore` 確認、pre-commit（Ruff + mypy）通過。

## 並行作業との衝突回避（重要）
- #2753（Daisy、PR #2827 open）が `src/tennis_scene/analytics/` に `point_outcome/` サブパッケージと Alembic revision `0003_point_predictions.py` を追加し、`analytics/README.md`・`analytics/db/models.py`・`analytics/export.py`・`analytics/geometry.py`・`analytics/ingest/v4_reader.py`・`clip_studio/score_chain.py` を変更している。**これらのファイルは編集しない。** Alembic revision も追加しない。
- 追加する境界規則が PR #2827 の HEAD（`git fetch origin pull/2827/head` で取得）でも成り立つかを確認し、結果を PR 本文に書く。成り立たない場合は規則を緩めず、違反内容を親へ報告する（`PARENT_RESULT` の報告に含める）。
- 他にも open PR が `pipeline/`・`configuration/`・`evaluation/` などを触っている。点検で必要な整理は最小限の import 更新にとどめ、無関係なリファクタリングをしない。

## キャッシュ identity
- `source_identity.py` の厳格照合を維持し、12個の `*_cache_compatibility.json` を byte-identical に保つ。基準 commit と新 HEAD の `source_digests(src)` 差分（追加・削除・変更パス数、全 `src` digest、互換 manifest 適用後の digest、`multiview_pose`・`multiview_tracking` の範囲 digest）と、意図した再計算範囲を PR 本文に書く。src を変えない場合はその旨と digest 一致を書く。既存キャッシュは削除しない。

## 対象外
- `visualization/` の再移動、`knowledge/` の過去記録の一括書換え、#2746 Re-ID 本実装や #2748 Phase 2 の機能追加、既定モデル・アルゴリズム・閾値の変更、`analytics/` の移動。

## 検証の注意（共有 `.venv` で `uv sync` を絶対に実行しない。GPU パッケージが消える）
- analytics と PostgreSQL のテストは、`uv.lock` 固定版の `sqlalchemy`・`psycopg`・`alembic` を worktree 内の git 管理外ディレクトリ（例 `outputs/analytics-test-deps/`、`git check-ignore` で確認）へ `uv pip install --target` などで展開し、`PYTHONPATH` で渡す。共有 `.venv` へは入れない。PostgreSQL は独立ポートで起動し、検証後に片付ける。
- 1分以上かかる pytest は共通指示どおり `parent.local_jobs` で起動して待機する。
- `tests/e2e/tennis_scene/test_video_batch_cli.py` は CLI サブプロセスに `timeout=30` があり、並列負荷で稀に時間切れになる。失敗したら単独で再実行して切り分け、結果を書く。

## 完了時の報告
ready PR の番号・完全な HEAD・base・点検結果の要約・追加した機械検査・検証結果（件数・所要時間）・キャッシュ identity 差分・PR #2827 との整合・未確認事項を報告し、PR CI の完了前に `state: "done"` を返す。
