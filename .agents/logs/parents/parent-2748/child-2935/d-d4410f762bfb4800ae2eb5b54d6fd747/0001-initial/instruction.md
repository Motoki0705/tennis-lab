# #2935 実装指示（C2: イベントの共通契約と、GT/Hybrid/Auto の3モードで同じ DB・同じ統計エンジンを動かす）

## 目的
子 Issue #2935 の本文（`gh issue view 2935`）の「具体的な変更内容・対象範囲」と Acceptance checklist を、すべて満たす。
- 注釈・ルール・モデルのイベントを、出典付きの共通 stream として扱う。
- 同じ DB と同じ統計エンジンを、GT・Hybrid・Auto の3モードで動かす。
  - Auto は GT 由来の入力を一切使わない。GT への静かなフォールバックもしない。
- 偏りのある率は、「算出不可・参考推定・上下限」を区別して出す。

## 実装の要点（詳細は子 Issue）
1. **イベントの共通契約**
   - stream の種類は annotation / rule / model の3つ。各 stream は producer・版・入力 digest・confidence・status を持つ。
   - V4 の採用フラグと、統計の対象にしてよいか（statistical eligibility）を別の列にする。
   - ネット接触と、ネット面の通過を別のイベントにする。
   - 最初の stream は、V4 注釈と既存の V3 3クラスルール（`analytics/point_outcome` の `auto_events`）。13クラスモデル（#2750）は待たない。
   - #2712・#2750 のモデル出力を、後から producer として登録できる入口を作る。登録の手順と検証を README に書く。
2. **入力方針と3モード**
   - 事実の種類（イベント・打者・選手 ID・スコア・終了原因・ライン判定・サーブ試行）ごとに、使ってよい stream と出典を、実行ごとの入力方針として明示する。
   - 方針とモードは、metric snapshot の実行記録に保存する。
   - GT モード: 注釈、確認済みスコア、終了原因 GT。終了原因 GT は兄弟の C1（#2934）が取り込む。C1 が未マージのうちは、方針の項目と拒否の検査だけを用意する。
   - Hybrid モード: 明示した組み合わせ。
   - Auto モード: rule・model の stream と、許可した試合設定（競技形式・初期スコア・最初のサーバー・コートのサイド）だけ。
   - 方針の外の出典が入力に混ざったら拒否する。
3. **Auto の選手 ID**
   - multiview-v5 のクリップ間 ID は注釈由来（`source="annotation"`）なので、Auto では拒否する。
   - v5 の追跡結果に #2775 の本番モジュール（`player_identity_linking`）を適用し、`source="auto_link"` の ID を作って Auto の入力にする。
   - v5 のリリース本体は書き換えない。出力は Git 管理外か、版付きの派生物として置く。
   - S3（#2913）の pair・A/B・サーブ試行・打球帰属が、auto_link の ID でも動くことを確認する。動かない箇所は理由付きの保留にする。
4. **推定の種類**
   - metric のレコードに、推定の種類（確定値・参考推定・上下限）と下限・上限の列を加える（Alembic revision を main の head に続ける）。
   - #2919 で結果に依存する経路として除外した単位から、取り得る値の範囲で上下限を出す。例: 除外した単位がすべてイン、またはすべてアウトだった場合。
   - 参考推定を出す場合は、方法を定義に書き、確定値と区別する。
   - 母集団や意味が変わる指標は、定義版を上げる。
5. **回帰テスト**
   - GT のファイル（`projects.json` のスコア、終了原因 GT、注釈由来の ID）を置かない環境で、Auto が DB 構築から集計まで動く E2E テスト。
   - 出典の混在を拒否するテスト、冪等性、DB 制約、定義版のテスト。
6. **実データでの実行**
   - multiview-v5 の全69 clip で、GT モードと Auto モードを同じ固定入力で実行し、セル状態の内訳と主要な差を出す。
   - oracle のクリップ境界を使う場合は、その旨を実行記録に残す。
   - 結果は `knowledge/runs/` に記録する。
   - 3モードの本格的な比較評価は C5（#2939）の担当なので、ここでは動作の確認と主要な数値までにする。

## 起点についての注意
- この worktree は、まだ main にマージされていない #2919 の最終 HEAD `4eb475fb28f874668ec46cdf03038ea28bcd9ed8` から作っている。#2919 は CI の再実行の後、親がマージする。
- PR を作る前に `gh pr view 2919 --json state` で、#2919 がマージ済みかを確認する。
  - マージ済みの場合: `origin/main` を取り込んでから PR を作る。
  - 未マージの場合: PR は作らずに branch を push し、最終報告で「#2919 のマージ待ち」と書いて終える。親がマージ後に PR の作成を指示する。

## 共通の前提・制約（#2748 後半: GT 統合と Auto 経路）
- 作業は親が用意した専用 worktree で行う（Codex は `run-worker --from origin/main`、Claude は親が `.claude/worktrees/` に作成）。PR を作る直前に `git fetch origin` し、`origin/main` を取り込む。そのうえで `--base main` の ready PR を作る。本文は日本語で書き、`Closes #<この子Issue>` を入れる。
- 仕様の正本は、子 Issue の本文と、親 #2748 の本文・合意コメントである。合意コメントは次の3件:
  - https://github.com/Motoki0705/tennis-lab/issues/2748#issuecomment-7256939147
  - https://github.com/Motoki0705/tennis-lab/issues/2748#issuecomment-7258191769
  - https://github.com/Motoki0705/tennis-lab/issues/2748#issuecomment-7258369135
- 既存の契約に従う: `src/tennis_scene/analytics/README.md`、`analytics/metrics.py`、`db/models.py`、#2914（PR #2919）で入った「確定経路の対応表」と経路別の計数。
  - 同じ事柄を2か所に書かない。
  - 静かなフォールバックを作らない。欠測・未確定は理由付きで明示する。
- 最終目標は、新しい試合の映像から注釈なしで統計を作る Auto 経路である。
  - GT は開発・評価・訂正にだけ使い、Auto には混ぜない。
  - Auto の経路が GT のファイルや注釈由来の行を読むコードを作らない。
- 対象データは meiji_4cam だけ。meiji_3cam など、ほかのデータセットは扱わない。
  - `data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v5`: v4 の配列・イベントを共有する。クリップ間 ID は注釈由来（`source="annotation"`）。69 clip、split は 47/11/11。
  - `multiview-v4`
  - `data/tennis_multiview/processed/meiji_4cam/projects.json`: 確認済みスコア。評価と GT モードにだけ使う。
  - `data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json`: 終了原因 GT。ai_draft 68・human_corrected 1。
  - 最終集計は #2882 の `multiview-v6` で後日行う。manifest の SHA-256 を明示指定し、同じ経路で入力を差し替えられる設計にする。
- 兄弟 Issue は C1 #2934 と C2 #2935 で、並行して実装する。担当の境界は次のとおり。相手の担当範囲を先回りして実装しない。
  - C1: 終了原因 GT のアダプターと保存テーブル、GT 由来の出典の種類、ライン判定の評価、GT と幾何判定の確定経路。
  - C2: イベントの共通契約、実行ごとの入力方針と3モード、推定の種類（確定値・参考推定・上下限）の列、Auto の auto_link ID。
  - 出典の種類と確定経路の対応表は共有の定数である。変更は最小限にし、マージ順に応じて main を取り込んで統合する。
  - Alembic の revision が必要なら main の head に続ける。兄弟が先にマージされたら、取り込んで `down_revision` を付け替え、head を1本に保つ。
- 共有 `.venv` で `uv sync` を絶対に実行しない（GPU パッケージが消える）。
  - PostgreSQL のテストでは、`uv.lock` で固定された版の `sqlalchemy`・`psycopg`・`alembic` を、worktree 内の Git 管理外のディレクトリ（例 `outputs/analytics-test-deps/`、`git check-ignore` で確認）へ展開し、`PYTHONPATH` で渡す。
  - PostgreSQL 17 は独立したポートで起動し、検証後に片付ける。
  - 1分以上かかる pytest や監査は `parent.local_jobs` で起動して待つ。
- テストは設計してから書く（`tests/README.md`）。単体テスト、PostgreSQL 結合テスト、`db check`、`tests/e2e/development/test_architecture_boundaries.py`、変更した Python の pre-commit（Ruff・mypy）を通す。
  - analytics から tennis_scene のほかのモジュールへの import は、境界検査の許可リストの範囲に限る。
- `src` の Python を変えると、全 src の source identity が変わる。
  - 互換 manifest（`pipeline/provenance/*_cache_compatibility.json`）は変更しない。
  - PR 本文には、analytics だけの変更で、全 src identity を使う経路が次回に再計算されることを書く。互換 manifest 適用後の digest が変わったかどうかも書く。
- 実データの評価・監査の結果と、閾値を決めた記録は `knowledge/runs/` に残す（knowledge-control skill）。test split で閾値を調整しない。
- PR 本文と公開コメントに、ローカルの絶対パス・セッション ID・個人のメールアドレスを書かない。

## 完了時の報告
次を PR 本文と最終報告に書く。PR CI の完了は待たずに終える。
- ready PR の番号、完全な HEAD、base
- 受入条件ごとの対処
- 検証結果（件数・所要時間）
- 実データの主要な数値
- 未確認の事項

