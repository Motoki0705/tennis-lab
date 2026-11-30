# #2939 実装指示（C5: GT・Hybrid・Auto の3モードの比較と、部品の置き換えによる誤差の伝わり方）

あなたは親 Issue #2748 の子 Issue #2939 の実装担当です。人間への質問はしません。判断が必要な点は、子 Issue・親の合意・既存の契約から決めます。決めた内容と理由は、最終報告に書きます。

## 目的
子 Issue #2939 の本文（`gh issue view 2939`）の「具体的な変更内容・対象範囲」と Acceptance checklist を満たします。このターンは段階 A です。分割していない映像の評価（3つ目の受入条件）の実測は、C6 #2961 の結果を待つ段階 B で行います。

## 起点（重要）
- この worktree は、C4 の ready PR #2977（branch `codex/parent-2748-issue-2938-primary`、HEAD `fc952d77ac672e3f9c6b487a7e4b1c9edf71371c`）から作っています。
  - C1 #2934・C2 #2935・C3 #2937 はマージ済みで、#2977 は main の上にあります。
  - #2977 は正式レビュー中です。C4 の API が変わったら、親が後のターンで取り込みを指示します。
- PR は作りません。commit して `git push -u origin <branch>` し、最終報告で「C4 のマージ待ち」と書いて終えます。
- 読むもの:
  - `src/tennis_scene/analytics/README.md`（入力方針・3モード・推定の種類・確定経路の対応表・Auto の点とスコア）
  - `analytics/input_policy.py`、`statistics_confirmation.py`、`statistics.py`、`point_outcome/`（`auto_point.py`・`stored.py`・`auto_score.py`・`score_candidates.py`）
  - 兄弟の記録（`knowledge/runs/`）
    - `run-i2934-meiji-v5-outcome-gt-line-calls`（C1: 終了原因 GT とライン判定の評価）
    - `run-i2935-v5-analytics-modes`（C2: 3モードのセル比較と `match-settings.json`）
    - `run-i2937-auto-point-rule-stream`（C3: Auto のポイントの評価）
    - C4 の記録 PR #2978 の `run-i2938-auto-score-ledger`（branch `codex/parent-2748-issue-2938-record`）
- Alembic は、できれば追加しません。必要なら、PR を作る時点の main の head の次にします。C4 が `0007` を使います。
- 統計の版は C4 で `analytics_statistics.v10` です。統計の定義を変えるなら、その次にします。
- knowledge のノード番号は、135以降にします。C4 の記録が126、C6 の記録が130以降を使います。記録を作る時点で、`origin/main` と兄弟の記録の branch の `.sequence` を確かめます。

## 親の判断（このターンで従うこと）
1. **3モードの比較**
   - 同じ固定入力（multiview-v5、69クリップ、oracle のクリップ境界、`match-settings.json`、C1 の選択は最低確信度 `high`）で、GT・Hybrid・Auto の31指標を比べます。
   - 指標ごとに、値・セル状態・推定の種類（確定値・参考推定・上下限・算出不可）を並べます。
   - 偏りのある率は、#2919 の安全側の規則のとおり、上下限か算出不可で出します。比較のために、上下限を点の値へ変えません。
2. **部品の置き換え（誤差の伝わり方）**
   - 対象の部品は、イベント、打者、選手 ID・A/B、ライン判定、ポイントの結果（勝者・終了原因・サーブ試行）、スコアです。
   - 置き換えた組み合わせは、それぞれ明示した入力方針として実行し、実行記録に、部品ごとの出典を残します。
   - 置き換えの結果を Auto と呼びません。Auto の経路は変えず、GT のファイルと注釈由来の行を読まないままにします。
   - 派生する部品は、実際の上流から作り直します。例: 「イベントは GT、ポイントの結果は状態機械」の組み合わせでは、状態機械を GT のイベントで走らせます。Auto のイベントから作った状態機械の出力を、GT のイベントと混ぜません。
   - C3 は、Hybrid で点の事実に `point_rule` を選ぶことを、受付で拒否しています（「1クリップで1つの注釈ストリーム」の契約のため）。この制限をどう扱うかは、ここで設計します。
     - 契約を壊さずに置き換えを表す形を選び、理由を書きます。新しい入力方針の種類を作るか、Hybrid の部品ごとの出典の選択を広げるかは、任せます。
     - どの形でも、組み合わせごとにどの出典を使ったかが一意に決まり、照合で検査できるようにします。黙って別の出典へ切り替える経路を作りません。
   - 置き換えは、GT から始めて部品を1つずつ Auto に替える列と、Auto から部品を1つずつ GT に戻す列の両方を基本にします。どちらかが契約上できない部品は、理由を書きます。
3. **部品ごとの精度**
   - 部品ごとの精度は、固定 split（train 47 / val 11 / test 11）で出し、報告の主な値は test にします。
   - 兄弟の記録の値を再利用するときは、同じ入力・同じ定義であることを確かめ、出典を書きます。
   - test で閾値や規則を調整しません。
4. **v6**
   - #2882 の multiview-v6 は未公開です。v5 で比較を完了します。
   - 差し替え手順（manifest の SHA-256 の明示指定と、入力の root の差し替え）を、v5 の manifest で検証して残します。例: 手順を2回実行し、出力がバイト一致することを確かめる。pin と root が合わないときは拒否されることを確かめる。
5. **分割していない映像（段階 B）**
   - C6 #2961 が、`video_000` の150〜450秒の試験区間で、2段目（共有コート、3D 姿勢、身体、auto_link、窓の SceneResult の取り込み、Auto）を実行中です。
   - このターンでは、比較の仕組みが、分割していない映像の結果を別の節として受け取れるようにだけ作ります。oracle 境界の評価と混ぜて集計しません。
   - 実測は、親が C6 の出力を渡す段階 B で行います。

## 進め方
- 早めに commit・push します。
- 次を通します: analytics 単体、PostgreSQL 結合、境界検査、`db check`、pre-commit。
- 比較レポートと置き換えの集計は、`knowledge/runs/` に記録します（knowledge-control skill）。記録は、実装と別の branch（`codex/parent-2748-issue-2939-record`）にまとめます。
- 最終報告（日本語）には、次を書き、`state: "done"` で終えます。
  - push した branch と完全な HEAD
  - 受入条件ごとの状態（段階 B に残すものを含む）
  - 置き換えの設計と、その理由
  - 検証の件数・所要時間
  - 3モードの比較と置き換えの主要な数値
  - C2〜C4 の契約に加えた変更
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
- 兄弟 Issue の担当の境界は次のとおり。相手の担当範囲を先回りして実装しない。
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

## C5 の補足（共通の前提への追記）
- 共通の前提にある「ready PR を作る」は、C5 では「C4 の上に作り、push だけにする」と読み替えます。
- 兄弟の担当範囲:
  - C1 #2934（マージ済み）: 終了原因 GT とライン判定の評価
  - C2 #2935（マージ済み）: 共通契約と3モード
  - C3 #2937（マージ済み）: Auto のポイント・サーブ・終了原因・勝者
  - C4 #2938（PR #2977、レビュー中）: Auto のスコア復元
  - C6 #2961: 分割していない映像の Auto（実行中）
