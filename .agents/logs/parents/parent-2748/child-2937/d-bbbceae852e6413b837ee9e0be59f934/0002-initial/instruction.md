# #2937 引き継ぎ指示（C3: Claude の実装 branch を Codex が仕上げて PR にする）

あなたは親 Issue #2748 の子 Issue #2937 の担当です。人間への質問はしません。

## 経緯
- 実装と69クリップの評価・試験実行は、Claude のワーカーが `claude/parent-2748-issue-2937`（HEAD `18bd9a8ca03c2b494d249212f2f9b91b9a1e6ab7`）で終えています。この worktree は、その HEAD から作りました。
- 人間の指示（2026-11-30）で、以後のワーカーは Codex だけになりました。そのため、仕上げをあなたが引き継ぎます。
- 前任が書いた PR 本文の下書きを、末尾に貼ります。仕様の正本は、子 Issue #2937 の本文（親が改訂済み）と、共通の前提にある合意コメントです。
- 子 Issue の範囲は、次のとおりです。
  - 段階 A（oracle のクリップ境界での実装と評価）
  - observed 境界の評価
  - ボール先行の1段目の試験実行と全長の見積もり
- 分割していない映像の窓の改善・2段目の自動化・全長の実行は、新しい子 Issue #2961（C6）に移しました。#2961 の範囲は実装しません。

## main の現状（起動時点で親が確認）
- `origin/main` の HEAD は `d7a40066565a248d3105bb5f8d2f6c98a8fa418f` です（C2 の PR #2955 のマージ）。C1 の PR #2957 は、`6408c0c67` でマージ済みです。
- Alembic: `0004_point_outcome_gt`（C1、`revision="0004"`）→ `0005_event_streams_and_estimates`（C2、`revision="0005"`）。C3 の revision は `0006`（`down_revision="0005"`）にします。
- knowledge: main の `knowledge/nodes/tennis_scene/.sequence` は、C1 の記録（ノード122）のマージで 122 です。C2 の記録 PR #2956（ノード123）は、親がこれからマージします。そのため、C3 の2件は **124・125** になる見込みです。記録 PR を作る直前に `origin/main` の `.sequence` を確かめ、その次から振ります。新しいノードは、base の `.sequence` より大きくなければなりません（`kg_history.validate_identity`）。
- C2 のワーカーが C3 向けに残した引き継ぎ:
  - `0005_point_rule_outcomes` を `0006` に振り直し、親 revision を C2 の `0005` に合わせる。
  - `point_winner` と `POINT_RULE_SOURCE` を、共通の `InputPolicy` に統合する。Auto の `outcome_gt=null` と、C1 の表を読まないことを保つ。ポイントの行は、検証済みの状態機械の出力に限って許可する。スコア復元（C4）は別の入力として扱う。
  - 形状特徴とライン判定の許可、予測イベントの coverage と統計適格性、推定の種類と上下限の保存時の検証を、状態機械の行にも適用する。
- C1 の終了原因 GT の評価用ローダー（`point_outcome/ground_truth.py`）は、C1 で `serve_attempts` と試行ごとの判定根拠（`outcome_gt/serve_evidence.py`）を持つように変わりました。C3 の評価の GT 読み込みは、これを正本にします。

## やること
1. **確認**
   - `git log origin/main..HEAD` と差分を読み、前任の下書きと実装が一致するかを確かめます。
   - 子 Issue の受入条件のうち、満たしていないものがあれば実装します。
2. **main の取り込み**
   - `origin/main` を取り込み、衝突を解消します。この branch は、C2 の古い head `e837e982c` の上に作られています。
   - C2 は、正式レビューの major に対処してからマージされました。主な変更は次のとおりです。
     - 出典と統計適格性の必須化
     - 推定の種類の必須化
     - coverage の外にある適格イベントの拒否
     - 予測専用の母集団と根拠
     - 上下限と根拠の整合の検証
     - downgrade の扱い
     - 本番の選手 ID 出力をそのまま Auto ingest に渡す共通経路
     - C1 の GT 選択の共通入力方針への統合
   - C3 の変更（`_AUTO` の `point_rule`、GT の `point_winner: projects_json`、`STATISTICS_VERSION` の更新、`point_eligibility()` の抽出、`team_a_court_side` の修正など）は、これらの新しい契約の上に載せ直します。
     - C2 で必須になった出典・推定の種類・coverage の検証を、状態機械の行もすべて満たすようにします。
     - 定義版や統計版の番号は、main の現行値の次にします。
   - C1（#2934）の終了原因 GT（`GroundTruthPoint.serve_attempts` を含む）と、C3 の評価が使う GT の読み込みが重なる部分は、main の実装を正本にします。GT の解釈を二重に持ちません。
3. **Alembic**
   - C3 の `0005_point_rule_outcomes` を、main の head の次の番号に付け替えます。`down_revision` は main の head にします。
   - head が1本であることを確かめます。
   - downgrade の扱いは、C2 が major 3 で定めた方針に揃えます。状態機械の点を保存した DB での downgrade も検証します。
4. **再検証と実データ**
   - 最終 HEAD で、次を通します: analytics 単体、PostgreSQL 結合、GT なしの Auto E2E、境界検査、`db check`、pre-commit。
   - 契約の変更で数値が変わりうるので、69クリップの評価（oracle と observed）と、Auto の集計からのセル状態の変化をやり直します。変化は記録に書きます。
   - ボール先行の1段目の試験実行（GPU）は、やり直しません。実装の差分がその結果に影響する場合は、影響の範囲を記録に書きます。
5. **knowledge の記録を、別の記録 PR に分ける**
   - 実装 PR には、knowledge の記録（`knowledge/nodes/...` と `knowledge/runs/...`）を含めません。
   - 記録は、別の branch（`codex/parent-2748-issue-2937-record`、`origin/main` から作る）に移します。
   - ノード番号は、取り込み後の `origin/main` の `knowledge/nodes/tennis_scene/.sequence` の次から振り直します（2件）。
   - 記録の数値・実装版のリンクは、取り込み後の実装 HEAD に合わせます。
   - `kg_validate --check-summary --base-ref origin/main` と `kg_repro_paths` を通します。
6. **PR を作る**
   - 実装の ready PR（`--base main`、本文は日本語、先頭に `Closes #2937`）を作ります。下書きを、新しい数値と取り込みの結果に合わせて書き直します。
   - 本文には、次を書きます。
     - 受入条件ごとの対処
     - 判断と理由（前任の判断を含む）
     - C2・C1 の契約に加えた変更
     - 検証の件数・所要時間
     - 実データの数値
     - キャッシュ identity（互換 manifest は不変、全 src digest の変化）
     - #2961 へ移した範囲
     - 未確認の事項
   - 記録の PR（`Refs #2937`、記録専用。実行証拠の JSON は parent-session の書式に従う）も作ります。
7. 最終報告に、次を書いて `state: "done"` で終えます。PR CI の完了は待ちません。
   - 2本の PR 番号
   - 完全な HEAD
   - 数値の変化
   - 衝突の解消で判断したこと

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


## C3 の補足（共通の前提への追記）
- 共通の前提にある「C1 と C2 を並行して実装する」は、C3 では「C1 と C2 はマージ済み。main の上に統合する」と読み替えます。
- 兄弟の担当範囲:
  - C4 #2938: スコア復元。C3 の PR の上で、後から作業する。
  - C5 #2939: 3モードの比較評価
  - C6 #2961: 分割していない映像

## 前任の PR 本文の下書き（参考。数値と構成は書き直す）

## 概要

#2937（C3）。#2753の状態機械（`point-outcome-v3/s4_geometry.v2`）を、C2（#2935）のAuto ingestのrule streamとして本番経路へ接続します。Autoで、次を推定して保存し、GT・Hybridと同じ統計エンジンへ渡します。

- ポイントの開始・終了
- 1st/2ndサーブとin/fault/let
- 終了原因
- 勝者

C2をbaseにしたブランチです。C2のマージ後に、差分をmainに対して確認してください。

## 変更点

### 保存（Alembic 0005、down_revision 0004）

`point_outcome_predictions.event_stream_id` を追加し、予測が引用したclipのevent streamへの外部キーを張りました。

`points` には `outcome_prediction_id` と `evidence_json` を追加しました。

- 状態機械の点には、得点・エラー評価を持たせない。check制約 `rule_point` で強制します。
- `terminal_cause_source=point_rule` を許可しました。

### 推論

状態機械の推論は `point_outcome/auto_point.py` に1つだけあり、#2753の評価と本番ingestが同じ関数を呼びます。判定の実装は二重化していません。

- `--clip-boundaries oracle`: clip全体を1点とします。
- `--clip-boundaries observed`: frame 0から区間を始めます。4.0 s以上ショットがない後のサーブ候補で、新しい区間を開きます。1st faultやletで終わる区間は、同じ側の次の区間へ連結します。
  - 勝者が決まっていない点の後に、同じエンド・同じサービスコートからサーブが打たれた場合は、新しい区間を開かずに同じ点を続けます（`analytics.point_rule.v2`）。train/valで過分割した8本は、どれもfaultかletの4.8〜7.0 s後のこの形でした。同じエンドから続く別の点では、サービスコートが必ず替わっていました。
- model streamは、状態機械が読む検出器の証拠を持ちません。そのためclipに `point_inference_requires_rule_stream` を記録し、静かに代用しません。

### Autoの点と入力方針

- C2の「Autoの点を拒否する」処理を、状態機械の点行に置き換えました。
- `_AUTO` のfact別sourceを追加しました（`point_winner`、`terminal_cause`、`serve_attempt` は `point_rule`）。
- GTの方針には `point_winner: projects_json` を明示しました。
- 状態機械の点は、自分の予測と同じclipのevent streamを引用していなければ拒否します。

### 統計（`STATISTICS_VERSION` v6）

`CONFIRMATION_POLICIES` に4つのrouteを追加しました。

- `point_rule_segment`
- `point_rule_winner`
- `point_rule_terminal_cause`
- `point_rule_serve_outcome`

勝者は両側を同じ終了証拠から判定するので、両側routeとして扱います。終了原因は、最後の接触だけを裁定する片側routeです。サーブのfaultは線の種類を持たないので、in側だけを供給します。

得点・ゲーム・機会の指標は `score_reconstruction_unavailable` のまま出しません（C4 #2938の範囲）。

### 選手とチーム

- 選手・組・A/Bは、S3とC2のauto_linkから写像します。
- 打者はS2から取ります。
- 試合設定から使う値は、ingest summaryに記録します。
  - 形式は状態機械の幾何に使います。
  - `team_a_court_side` は組の固定に使います。
  - 初期スコアと先サーブは、match contextに保存するだけです。

Autoの経路は `projects.json`、終了原因GT、注釈行を読みません。C2のGT-freeのAuto E2Eテストを、状態機械の点まで拡張しました。

### 評価

- `point_outcome evaluate-stored` を追加しました。保存済みの予測を、統計生成と同じGT-freeのexport範囲から読み戻します。そのうえで、既存の `ground_truth.py`（`projects.json` と終了原因GT）と照合します。
- 評価はtrain、val、test、全体に分けて出します。
- GTの解釈は新設していません。`GroundTruthPoint.serve_attempts` に、既存loaderが検証済みの試行行を保持するだけです。
- 重複点の扱いは `point_eligibility()` に切り出し、既存の `evaluate()` と共有しました。

## 実データ（Meiji v5、69クリップ、CPU）

oracleクリップ境界で、保存した予測の値が#2753 v3の `auto_events` 評価と全体・testとも一致しました。

| 指標 | 値 |
|---|---|
| 勝者の判定 | 32/69、誤り0（testは2/11） |
| 原因 | macro F1 .589、誤確定1/30 |
| 得点後一致（(B)、P0/P1/P2） | 1/7/32 |

部品の精度（全体）:

| 部品 | 値 |
|---|---|
| 開始サーブの検出 | 66/69 |
| サーブ試行 | recall .851、precision 1.0 |
| サーブ番号 | 71判定のうち70正解 |
| in/fault/let | 57判定のうち53正解。letは0/4 |
| サーブ側チーム（正解） | 63/69 |
| 得点チーム（正解） | 29/69 |

統計のセルは、C2 Autoの報告8件から110件になりました。

observed境界は、修正前は9本が2点に分かれ、`point.played_count` が78（実際は69）でした。継続の規則を入れた後は、次のようになりました。

- 69本すべてが1点になり、`point.played_count` は69/69です。
- 点の行は、69本すべてでoracleの行と全項目が一致しました。
- testの1本も、train/valで決めた規則のまま1点になりました。

split別の表、誤差伝播、段階Bの見積もりは、knowledgeのnode 121とrun `run-i2937-auto-point-rule-stream` にあります。

### 段階B: 未分割動画でのボール先行1段目の試験実行

`video_000` の150〜450 sで、ボール先行の1段目を実行しました。区間にはoracleクリップが12本あります。工程は、チャンクの書き出し、i935のボール2D、固定カメラでの3D、窓の切り出しです。ボール工程はGPU halfで1,218 sでした。

窓の定数は、train+valの被覆が95%以上のうち、窓の割合が最小のものを選びました。被覆はtrain+val 56/58、test 11/11、試験区間12/12です。ただし、窓が試験区間の79.6%を覆いました。全長に外挿したGPU時間は、どちらも上限の1.3倍を超えました。

- ボールと人物: 26.7 h（上限22.1 h）
- 身体復元: 2.53 h（上限1.95 h）

GPUの条件を満たす設定では、train+valの被覆は67%以下でした。2条件を同時に満たせないため、全長のB2は投入していません。点の間にもボールの飛行（返球など）があり、点の中の検出欠落（最大7.3 s）と、結合間隔では分けられませんでした。記録はnode 122とrun `run-i2937-b2-ball-first-pilot` にあります。

## 互換性とidentity

- 互換manifest（`pipeline/provenance/*_cache_compatibility.json`、13件）は、C2のHEADとbyte単位で同一です。
- full-srcのsource identityは、raw・default・standard_recipe・tensorrtのすべてで次のように変わります。
  - C2のHEAD: `1e730297a21e6698e2ad6f5c7ec8de9c371694cde45a28589ef6f5717e2eb9c2`
  - このブランチ: `bb9a595861dff2f79cd4f187ac612533fff6d9bfe0c8a0c8c830fa3c18cb3310`
- `src` 配下の変更は、analyticsとそのテストだけです。そのため、再構成キャッシュの互換性には影響しません。
- GTのregression: C2のGT統計と、このブランチのGT統計は、値・状態・除外単位が一致しました（IDを除いて比較）。差は次の3点です。
  - `point.played_count` の母集団名が `score_confirmed_or_rule_segmented_points` に変わった。
  - `point.terminal_cause_count` の母集団名が `subject_losses_with_a_reviewed_or_rule_termination_classification` に変わった。
  - `STATISTICS_VERSION` がv6になった。

## 検証

- analytics unit、PostgreSQL integration、architecture boundaries、`db upgrade`、`db check`
- pre-commit（ruff、mypy）
- `kg_validate.py --check-summary`（0 error）。`--base-ref origin/main` では、mainにだけある `run-i2914-meiji-statistics-shared-inputs` の4ファイルが「削除」と判定されます。C2・mainの取り込み前のbase差によるものです。mainがnode 120を使ったため、このブランチのnodeは121・122へ振り直しました。

🤖 Generated with [Claude Code](https://claude.com/claude-code)
