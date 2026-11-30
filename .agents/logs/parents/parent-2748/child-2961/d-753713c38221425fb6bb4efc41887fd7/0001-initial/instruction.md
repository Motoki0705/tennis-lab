# #2961 実装指示（C6: 分割していない試合映像から、注釈なしで Auto の統計まで通す。今回は段階 A）

あなたは親 Issue #2748 の子 Issue #2961 の実装担当です。親（別のセッション）が作った専用 worktree で作業し、branch を push して報告します。人間への質問はしません。判断が必要な点は、子 Issue・親の合意・既存の契約から決めます。決めた内容と理由は、最終報告に書きます。

## 目的
子 Issue #2961 の本文（`gh issue view 2961`）の「具体的な変更内容・対象範囲」と Acceptance checklist を満たします。
- 対象は `meiji_4cam/video_000` の全体（分割していない試合映像）です。
- 注釈なしで、Auto 経路の入力（ボール・選手の3D、ポイント境界）を作ります。
- それを C3 の Auto の点・サーブ・終了原因・勝者と統計まで通します。

## この指示は2段階（今回は段階 A だけ）
- **段階 A（今回）**
  1. 窓の切り出しを改善する。
  2. 1段目を `src` の道具にする。
  3. 2段目を自動化する。
  4. 試験区間（150〜450 s）で2段目まで通し、評価する。
  5. 全長の GPU 時間・保存容量を外挿する。
  - 終わったら branch を push し、最終報告に見積もりを書いて終了します。
  - 全長の実行は、training queue に投入しません。
- **段階 B（親が見積もりを確認してから、別ターンで指示）**: `video_000` 全体の実行と評価。

## 起点（重要）
- この worktree は、C3 の ready PR #2970（branch `codex/parent-2748-issue-2937-primary`、HEAD `3fa63ad426503ae906bc024ef8ebdbd1dad44076`）から作っています。
  - #2970 は正式レビュー中です。C3 の API が変わった場合の取り込みは、親が後のターンで指示します。
- PR は作りません。commit して `git push -u origin <branch>` し、最終報告で「C3 のマージ待ち」と書いて終えます。
- 読むもの:
  - C3 の実装: `analytics/point_outcome/auto_point.py`（observed 境界、`segment_points`）、`ingest/auto.py`（試合設定）、analytics README の Auto の点の節
  - C3 の試験の記録（記録 PR #2971、branch `codex/parent-2748-issue-2937-record`）: `knowledge/runs/run-i2937-b2-ball-first-pilot/`
    - `README.md`: 計測、窓の定数、点の間の飛行、未確認と限界
    - 1段目の道具: `run_stage1.sh`・`export_chunks.py`・`ball_stage.py`・`ball_windows.py`・`tune_windows.py`・`extrapolate.py`
  - C3 の評価の記録: `knowledge/runs/run-i2937-auto-point-rule-stream/`（`match-settings.json`、oracle と observed の評価）
  - `src/tennis_scene/README.md` と v5 の構築の記録（共有コート、i2444→i2445→i2446 の連鎖、AutoRelease、auto_link）

## 実装の要点（詳細は子 Issue）
1. **1段目を `src` の道具にする**
   - C3 の試験の道具は、knowledge の記録のスクリプトです。これを `src/tennis_scene` の適切な場所へ、テスト付きのモジュールとして移します。対象は、チャンクの書き出し、ボール工程、窓、窓の書き出しです。
   - 置き場所は README から判断します。再利用できる部品は `src/utils` に切り出します。
   - 記録のスクリプトと同じ処理を二重に持ちません。記録は、そのときのコードの証拠として残します。
   - 前任が直した、窓の書き出しの登録 lock の入れ子（`6b9595c88`）を引き継ぎます。
   - 書き出しは、queue の外の CPU ジョブに分けます。GPU の枠を、書き出しのあいだ保持しません。
2. **窓の切り出しの改善**
   - 目標: 試験区間の oracle クリップの95%以上を覆い、窓の割合を C3 の0.796より下げます。
     - GPU の条件から逆算した割合の上限は、線形で0.612です（C3 の記録）。これを目安にします。
   - 手掛かりの例:
     - ボールの飛行
     - 選手の位置（サーブの構え、ベースライン付近の静止など）
     - 検出器の3D有効率の改善
   - 点の間の飛行（サーバーへの返球、サーブ前のバウンド）を、窓から外します。
   - 定数と規則は train/val のクリップで決めます。test では調整せず、報告だけに使います。
     - 選択の規則は、調整を流す前に決めて記録します（C3 の `tune_windows.py` と同じ方針）。
   - 窓の作成と Auto の入力には、検出器の出力だけを使います。注釈由来のボール・イベント・選手 ID と、`projects.json`・終了原因 GT は使いません。
     - v4/v5 のボールや注釈は、評価の参照にだけ使います。
     - 選手の位置を使うなら、Auto で使える経路（人物検出・追跡・S3 の auto_link）から得ます。
     - 選手の位置を全区間で求めると、人物工程の GPU 時間が増えます。その時間も見積もりに入れます。
3. **2段目の自動化**
   - 窓ごとに v5 の recipe を流す経路を作ります。対象は、共有コート、i2444→i2445→i2446 の連鎖、窓用の AutoRelease、auto_link です。
   - そのうえで、C3 の Auto ingest（observed 境界）→ 点・サーブ・終了原因・勝者 → 統計まで通します。
   - 窓は v5 の69クリップと別の版付きの出力にします。v5 のリリース本体は書き換えません。
   - 中間生成物は、Git 管理外の outputs に版付きで置きます。
   - 既存の pipeline の部品を使い、同じ処理を新しく書き直しません。足りない部品は、汎用にして既存のモジュールへ加えます。
4. **試験区間の実行と評価**
   - 150〜450 s で、1段目と2段目を通します。
   - GPU ジョブは training queue（`.agents/skills/training-queue/SKILL.md`）で実行します。
     - queue の状態は、元の repo root の `.training_queue/` を共有します。
     - 試験区間の GPU 時間は、合計約8時間までを目安にします。超えそうな場合は、試験区間を縮めて理由を記録します。
   - 評価する項目:
     - oracle クリップとの境界の一致（クリップの被覆、点の開始・終了の誤差、余分な点・欠けた点）
     - C3 と同じ部品の精度（開始サーブ、サーブ番号、in/fault/let、終了原因、勝者）
   - 結果は、C3 の oracle 境界の評価と分けて報告します。
   - 試験区間のクリップ12本は、大半が train/val です（C3 の記録）。標本内の値であることを明記します。
5. **全長の見積もり**
   - 試験区間の実測から、全長（0〜1,946.8 s）の値を外挿します。
     - 工程ごとの GPU 時間・CPU 時間・保存容量
     - 必要な空き容量（`df` で確認した現在の空きと比べる）
     - 失敗時のやり直し単位
   - 段階 B の実行案を1つ推奨します。
6. **記録**
   - 結果を `knowledge/runs/` に記録します（knowledge-control skill）。
   - 記録は、実装と別の branch（`codex/parent-2748-issue-2961-record`）にまとめてかまいません。PR にするのは、C3 のマージ後です。

## 番号の衝突について
- knowledge のノード番号は、記録を作る時点の `origin/main` の `.sequence` より大きくします。
  - 兄弟の未マージの記録があります。C3 の #2971 が 124・125 を、C4 が 126〜129 を使う見込みです。
  - C6 は 130 から使います（番号の飛びは許されます）。振り直しが必要なら、親が指示します。
- Alembic の revision は、できるだけ作りません。必要なら `0008` とし、最終報告に書きます（C4 が `0007` を使う可能性があります）。

## 進め方
- 利用上限などで途中終了しても続きから再開できるように、意味のある単位で早めに commit・push します。
- 長い GPU・CPU ジョブは、training queue または `parent.local_jobs` で起動し、待機を親の仕組み（worker の `state: "waiting"`）で渡します。
- 次を通します。
  - 新しいモジュールの単体テスト
  - 変更した analytics の単体テストと PostgreSQL 結合テスト
  - 境界検査
  - pre-commit
- 最終報告（日本語）には、次を書き、`state: "done"` で終えます。
  - push した branch と完全な HEAD
  - 受入条件ごとの状態（段階 A で済んだもの、段階 B に残るもの）
  - 検証の件数・所要時間
  - 試験区間の主要な数値（窓の割合・被覆・境界の一致・部品精度）
  - 全長の見積もり表と推奨案
  - C3 の契約に加えた変更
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


## C6 の補足（共通の前提への追記）
- 共通の前提にある「C1 と C2 を並行して実装する」と「ready PR を作る」は、C6 では次のように読み替えます。
  - C3 の上に作る。
  - push だけにする。
- 兄弟の担当範囲:
  - C1 #2934（PR #2957、マージ済み）: 終了原因 GT とライン判定の評価
  - C2 #2935（PR #2955、マージ済み）: 共通契約と3モード
  - C3 #2937（PR #2970）: Auto のポイント・サーブ・終了原因・勝者。クリップ単位の評価と1段目の試験
  - C4 #2938（実装中）: スコア復元
  - C5 #2939: 3モードの比較評価
- C6 の変更は、主に pipeline 側（`src/tennis_scene` の窓・2段目）にあります。analytics の契約は、C3 のものをそのまま使います。
  - analytics を変える必要がある場合は、最小限にします。変えた箇所と理由は、最終報告に書きます。
- pipeline を変えると、互換 manifest（`pipeline/provenance/*_cache_compatibility.json`）の対象が変わることがあります。
  - 互換 manifest は変更しません。
  - 既存のキャッシュ digest が変わるかどうかを確認し、最終報告に書きます。
