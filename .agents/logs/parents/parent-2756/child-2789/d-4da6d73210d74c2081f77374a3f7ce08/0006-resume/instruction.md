# PR #2888 正式レビュー Round 1 の major 4件の修正指示（親は4件すべて採用）

対象 HEAD `773c017370244b09ad873dc75156718b7534be62`。以下を同じ PR branch に追加 commit で修正し、push する。修正前に `git fetch origin` し、main が進んでいれば `origin/main` を取り込む（merge でも rebase でもよいが、PR 本文の実行証拠は最終 HEAD で更新する）。

## major 1: 公開処理の旧再 export を削除し、利用側を定義元へ移す
- `src/tennis_scene/generate_dataset/pseudo_annotation.py:14` と `:82` が `pipeline.orchestration.dataset_publication` の `ANNOTATION_RELATIVE_DIR`・`ANNOTATION_SCHEMA_VERSION`・`scene_array_manifest` を再 export している。この再 export を削除し、利用側（少なくとも `src/tasks/slcs/data/annotation.py:25`、`tests/support/tennis_scene/annotations.py:13`、`tests/benchmarks/component_pipeline.py:46`）を定義元 `src.tennis_scene.pipeline.orchestration.dataset_publication` から直接 import する形へ移す。
- 同じ種類の「他モジュールの定義を import して `__all__` や別名で公開しているだけ」の再 export が tennis_scene の他の package・module に残っていないかを AST で全量確認し、見つけたら同様に整理する（`__init__.py` に限らない）。確認方法と件数を PR 本文に書く。
- 可能なら、他モジュール由来の名前を `__all__` に載せる再 export を検出する境界検査を追加する（明示的な許可リストは理由付きで）。

## major 2: 文字列で指定した禁止 import が境界検査を通過する
- `tests/e2e/development/test_architecture_boundaries.py:1446` 付近の検査関数が、`importlib.import_module("...")`・`import_module("..runner", __package__)` のような相対名・`__import__("...")`・条件分岐内や関数内の動的 import を見逃す。定数文字列で解決できる動的 import（絶対名・`package=` 付き相対名・`__package__` 相対）を境界検査と旧パス検査の両方に含める。
- 回帰ケースとして、runtime → `pipeline.recipes.standard` の `import_module`、ground_truth の条件分岐内 `__import__("src.tennis_scene.pipeline.components.ball.ball_detection")`、archive など library → scripts の動的 import、旧 runner の相対 `import_module("..runner", __package__)` を固定し、注入時に失敗・除去後に通過することを確認する。
- 定数で解決できない動的 import（変数名など）は、tennis_scene 内の出現箇所を列挙し、意図的なもの（Hydra `_target_` 解決など）は理由付きの許可リストにする。黙って無視しない。

## major 3: 分析側からアプリ実装への直接依存を検査で防げない
- `analytics/` 全体（全モジュール、関数内の遅延 import と動的 import を含む）について、今回分離したアプリ実装（少なくとも `clip_studio.web`・`clip_studio.export`・`generate_dataset.pseudo_annotation`・`visualization.blender.export.bundle`、および再構成の実行側 `pipeline.orchestration`・`pipeline.runtime`・`pipeline.components`・`pipeline.recipes`）への依存を禁止する規則を `:1938` 付近の禁止先に加える。
- 既存の正当な依存（`clip_studio.project`・`clip_studio.score_chain`・`generate_dataset.manifest`・camera 関連・`pipeline.storage` など、点検表で確認済みのもの）は明示的な許可リストとして残す。
- 冷起動検査（`:1997` 付近）は代表モジュールだけでなく analytics の全モジュールを対象にするか、AST 規則で関数内 import を含めて担保していることを明確にする。
- 回帰ケース: `analytics/hitter_audit.py` の関数内 `clip_studio.web` import と `analytics/metrics.py` からの `generate_dataset.pseudo_annotation` import を注入すると失敗する。
- 注意: `src/tennis_scene/analytics/` のファイルは編集しない（#2753 の PR #2827 と衝突するため）。検査側だけで対応する。PR #2827 の HEAD（`git fetch origin pull/2827/head`）と本 PR の仮マージで、強化後の規則が違反0件のままか確認し、PR 本文に書く。違反が出る場合は規則を緩めず、内容を報告に含める。

## major 4: README のイベント注釈手順が v4 の入力と出力を誤って案内する
- `src/tennis_scene/pipeline/README.md:60` は出力を v3、`:69`・`:74` は注釈方式の入力として固定 `multiview-v2` manifest を案内しているが、実装（`pipeline/components/events/event_detection.py:119`・`:174`）では注釈スキーマ v2 は固定 `multiview-v3` manifest を要求し SceneResult v4 を出力する。`generate_dataset/README.md:28` にも v3 固定の記述があるが、公開処理は v3 と v4 の両方を受け付ける。
- 注釈版・必要な manifest・出力 SceneResult 版の対応表を `pipeline/README.md` の1か所に集約し、`generate_dataset/README.md` からは参照リンクにする（同じ内容を2か所に書かない）。他の README（`src/tennis_scene/README.md`・`multiview_scene/README.md` 等）にも同種の版の記述があれば実装と照合して直す。記述は実装のコード位置から確認すること。

## 検証
- 修正後の最終 HEAD で、`tests/e2e/development/test_architecture_boundaries.py`、`tests/unit/tennis_scene/`、`tests/unit/tasks/slcs/`（`src/tasks/slcs/data/annotation.py` の利用側）、`tests/integration/tennis_scene/`、`tests/e2e/tennis_scene/`、`tests/unit/utils/configuration/` を実行する。analytics 単体と PostgreSQL 結合は、analytics を触らない場合でも境界検査の変更に伴い1回実行する（共有 `.venv` で `uv sync` 禁止。依存は worktree の Git 管理外へ展開）。1分以上かかる pytest は `parent.local_jobs` で起動する。
- 変更した Python ファイルの pre-commit（Ruff + mypy）。
- キャッシュ identity: src の差分が増えるため、`source_digests(src)` の差分・全 src digest・互換 manifest 適用後 digest・`multiview_pose`[local path]`multiview_tracking` の範囲 digest と再計算範囲を PR 本文で更新する。互換 manifest 12件は byte-identical を維持する。

## 完了時の報告
major ごとの対処（変更ファイル・追加した回帰ケース・注入確認の結果）、最終 HEAD、検証結果（件数・所要時間）、キャッシュ identity の更新、PR #2827 との仮マージ結果を PR 本文と報告に書き、PR CI 完了前に `state: "done"` を返す。
