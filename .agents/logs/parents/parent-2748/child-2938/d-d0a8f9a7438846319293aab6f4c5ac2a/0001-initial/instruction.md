# #2938 実装指示（C4: Auto で、初期スコアと試合設定だけから C3 の推定ポイント列のスコアを復元する）

あなたは親 Issue #2748 の子 Issue #2938 の実装担当です。人間への質問はしません。判断が必要な点は、子 Issue・親の合意・既存の契約から決めます。決めた内容と理由は、最終報告に書きます。

## 目的
子 Issue #2938 の本文（`gh issue view 2938`）の「具体的な変更内容・対象範囲」と Acceptance checklist を満たします。

## 起点（重要）
- この worktree は、C3 の ready PR #2970（branch `codex/parent-2748-issue-2937-primary`、HEAD `3fa63ad426503ae906bc024ef8ebdbd1dad44076`）から作っています。
- C1（#2957）と C2（#2955）はマージ済みで、#2970 は main の上にあります。#2970 は、これから正式レビューを受けます。C3 の API が変わった場合の取り込みは、親が後のターンで指示します。
- PR は作りません。commit して `git push -u origin <branch>` し、最終報告で「C3 のマージ待ち」と書いて終えます。
- 読むもの:
  - C3 の実装: `analytics/point_outcome` の `auto_point.py`・`stored.py`、`db/auto_points.py`、`input_policy.py` の `point_rule`、Alembic `0006_point_rule_outcomes`、README の Auto の点の節
  - C3 の記録: 記録 PR #2971 の `knowledge/runs/run-i2937-*`（branch `codex/parent-2748-issue-2937-record`）
  - #2753 の `point_outcome/scoring.py`（`reconstruct_scores`、anchor 方針 P0/P1/P2）
- Alembic が必要なら、`0006` の次に `0007` を作ります。
- knowledge のノード番号は、記録を作る時点の `origin/main` の `.sequence` より大きくします。C3 の記録 #2971 が 124・125 を使うので、126 以降になる見込みです。

## 実装の要点
1. **スコアの復元**
   - `reconstruct_scores` を、C2 の試合設定の入力と、C3 が保存した Auto の推定ポイント列（勝者側・サーブ側・停止理由）につなぎます。
   - 判定の実装を、#2753 の評価用コードと二重に持ちません。
   - 試合設定は、C2 の記録の `match-settings.json` と同じ運用者入力です: ソフトテニス・9ゲーム、初期スコア 0-0、最初のサーバー A、初期の A 側 +Y。
2. **anchor の扱い**
   - Auto では、確認済みのカウントを途中で与える anchor（`P1`・`P2`）を使いません。入力方針で拒否し、拒否のテストを書きます。
   - `P0`（初期スコアだけ）が Auto の方式です。GT・Hybrid では、P1・P2 を明示した場合だけ使えます。
3. **コートの側の交代**
   - S3（#2913）のペア幾何と、スコアから決まるサーバーの整合で扱います。
   - 矛盾は停止理由にします。
4. **停止**
   - スコアのずれ・矛盾・欠けたポイントで停止したら、理由を明示します。黙って先へ進めません。
   - 停止の後に再開できる条件（例: 明示した anchor）は、GT・Hybrid だけにします。
5. **統計への接続**
   - 復元したスコアを、Auto の入力方針の `score` の出典（例 `auto_score`）として保存します。
   - C3 が `score_reconstruction_unavailable` で出していなかった、スコアが必要な指標を、Auto で出せるようにします。
   - 確定経路の対応表（`statistics_confirmation.py`）での扱いは、理由付きで決めます。復元の停止や、ずれのある区間の扱いも含めます。
   - 推定の種類（確定値・参考推定・上下限）は、C2 の規則に従います。Auto の値は、推定であることが出典で分かるようにします。
6. **評価**
   - `projects.json` の確認済みスコアに対して、評価します。
     - ポイント前後のカウントの完全一致率
     - ゲーム・セットの一致率
     - ずれの発生箇所と、その原因になった部品（勝者・サーブ側・欠けた点・側の交代）
     - 停止の回数と理由
   - 固定 split（train 47 / val 11 / test 11）と全体で報告します。oracle のクリップ境界を使うことを、実行記録に残します。
   - test で閾値を調整しません。
7. **実データでの実行と記録**
   - multiview-v5 の全69 clip で実行し、C3 の Auto の集計からのセル状態の変化を出します。
   - 結果を `knowledge/runs/` に記録します（knowledge-control skill）。
   - 記録は、実装と別の branch（`codex/parent-2748-issue-2938-record`）にまとめてかまいません。PR にするのは、C3 のマージ後です。

## 進め方
- 早めに commit・push します。
- 次を通します: analytics 単体、PostgreSQL 結合、GT なしの Auto E2E、境界検査、`db check`、pre-commit。
- 最終報告（日本語）には、次を書き、`state: "done"` で終えます。
  - push した branch と完全な HEAD
  - 受入条件ごとの状態
  - 検証の件数・所要時間
  - 評価の主要な数値
  - C2・C3 の契約に加えた変更
  - 未確認の事項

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


## C4 の補足（共通の前提への追記）
- 共通の前提にある「C1 と C2 を並行して実装する」と「ready PR を作る」は、C4 では次のように読み替えます。
  - C3 の上に作る。
  - push だけにする。
- 兄弟の担当範囲:
  - C1 #2934（PR #2957）: 終了原因 GT とライン判定の評価
  - C2 #2935（PR #2955）: 共通契約と3モード
  - C3 #2937: Auto のポイント・サーブ・終了原因・勝者
  - C5 #2939: 3モードの比較評価
  - C6（新設）: 分割していない映像
