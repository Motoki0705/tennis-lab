# #2934 引き継ぎ指示（C1: Claude の実装 branch を Codex が仕上げて PR にする）

あなたは親 Issue #2748 の子 Issue #2934 の担当です。実装と69クリップの監査は、Claude のワーカーが `claude/parent-2748-issue-2934`（HEAD `12690bd7a52962b50d009f023401372739c439fa`）で終えています。この worktree は、その HEAD から作りました。人間の指示（2026-11-30）で、以後のワーカーは Codex だけになったため、仕上げをあなたが引き継ぎます。人間への質問はしません。

前任の最終報告を末尾に貼ります。仕様の正本は、子 Issue #2934 の本文と、共通の前提にある合意コメントです。

## やること
1. **確認**
   - `git log origin/main..HEAD` と差分を読み、前任の報告と実装が一致するかを確かめます。
   - 子 Issue の受入条件のうち、満たしていないものがあれば実装します。
2. **main の取り込み**
   - `origin/main` を取り込みます。#2919（S5/S6）と記録 PR #2921 は main にマージ済みです。
   - 衝突を解消し、次を最終 HEAD でやり直します: analytics 単体、PostgreSQL 結合、`tests/e2e/development/test_architecture_boundaries.py`、`db check`、pre-commit。
3. **knowledge の記録を、別の記録 PR に分ける**
   - 実装 PR には、knowledge の記録（`knowledge/nodes/...` と `knowledge/runs/...`）を含めません。
   - 記録は、別の branch（`codex/parent-2748-issue-2934-record`、`origin/main` から作る）に移します。
   - ノード番号は 122 に振り直します。#2921 が 120 を使い、兄弟の C2（#2935）の記録 PR が 121 を使うためです。
   - 記録の数値・実装版のリンクは、取り込み後の実装 HEAD に合わせます。監査をやり直す必要があるかどうかは、実装の差分で判断します。
   - `kg_validate --check-summary --base-ref origin/main` と `kg_repro_paths` を通します。
4. **Alembic**
   - 本 branch の `0004` は、main の head `0003` の次のままにします。
   - 兄弟の C2（PR 作成中）も `0004` を作っています。どちらが先にマージされても、後の側が `down_revision` と番号を付け替えます。PR 本文にその旨を書きます。
5. **PR を作る**
   - 実装の ready PR（`--base main`、本文は日本語、先頭に `Closes #2934`）を作ります。
   - 本文には、次を書きます。
     - 受入条件ごとの対処
     - 判断と理由（前任の判断を含む）
     - 検証の件数・所要時間
     - 実データの数値
     - キャッシュ identity（互換 manifest は不変、全 src digest の変化）
     - 未確認の事項
   - 記録の PR（`Refs #2934`、記録専用。実行証拠の JSON は parent-session の書式に従う）も作ります。
6. 最終報告に、2本の PR 番号と完全な HEAD を書き、`state: "done"` で終えます。PR CI の完了は待ちません。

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


## 前任（Claude）の最終報告

PRは作っていません。#2919 がまだ OPEN のため、branch を push して作業を終えました。69クリップの監査中にGT接続の不具合を2件見つけ、直してから監査をやり直しました。下の数値はすべて修正後の実行によるものです。

**branch と HEAD**
- branch: `claude/parent-2748-issue-2934`（push済み）
- HEAD: `12690bd7a52962b50d009f023401372739c439fa`
- 起点は #2919 の最終HEAD `4eb475fb28f874668ec46cdf03038ea28bcd9ed8`。`origin/main`（`c08acb31f`）をマージ済み。
- 監査を実行したのは `8a9a09037` です。HEADとの差は knowledge の記録だけです。

## 監査で見つけて直した2件
1. **GTで原因が決まった点のラリー長がすべて未知になっていた**
   - 原因: GTファイルは終端イベントの中心フレームを持ちます。ラリーをそこで切ると、終端イベント自身の時間幅が範囲外に出て、確実な系列という条件を満たしませんでした。
   - 影響: GTで原因が決まった58点すべてのラリー長が未知になり、GTなしで確定していた12セルも使えなくなっていました。
   - 修正: GTなしの経路と同じく、終端イベントの時間幅の上端までを範囲にしました。ラリー長の確定は12点から32点に増えました。
2. **GTのサーブ試行が入れた打球に出典が残っていなかった**
   - GTのサーブ試行は、S3の文脈保留（`serve_restart_interrupted` など）を解きます。これで4件のサーブが、打球数・幾何候補率などの母集団に入りました（幾何候補率では72セル）。
   - ところが固定経路のセルにはGTラベルが記録されず、AI下書き由来だと見えませんでした。
   - 修正: どの経路でもGTラベルと下書きの単位を記録するようにしました。幾何の判定そのものは今もGTを読みません。

## 受け入れ条件ごとの対応
- **GTの保存**: 69点を保存しました。
  - 出典は ai_draft 68・human_corrected 1、確信度は high 58・low 11です。
  - 原因は out 22（long 14、wide 8）、unknown 7で、指定の件数と一致しました。
  - GTの基準はV4で、V5が基準として宣言するV4と一致しました。2回目の保存は同じ行を再利用し、何も変わりませんでした。
  - Alembic `0004` は main の head `0003` の次で、head は1つです。
- **テスト**: SHA-256の照合、再保存で変わらないこと、同じ版で内容が違うGTの拒否、改ざんした入力の拒否、ai_draft が manual_confirmed にならないこと（DBの制約で拒否）を、単体とPostgreSQLの両方で確認しています。
- **実行ごとの方針**: 方針の3つの引数は、全部渡すか全く渡さないかのどちらかです。一部だけ渡すとエラーになります。
  - 方針なしではGTを読まず、既定値にも切り替わりません（README・CLIに記載）。
  - 各セルが自分の方針を記録し、経路ごとにGTの出典と下書きの単位を列挙します。default / low / 下書き除外の3方針をfixtureで手計算と照合しました。
- **経路の判断**:
  - GT終端: 点単位の原因・エース・ダブルフォルトでは独立、打球・着地の率では結果依存です。決めた打球にしかGTの結果が付かないためです。
  - GTサーブ: インもフォルトも付けうるので独立です。
  - 幾何候補: 固定経路で、確定率とは別のセル `conditional.landing_geometry_out_rate` に出します。
- **ライン判定の評価**: 参照の種類ごとに、混同行列、アウトの適合率・再現率・F1、カバレッジ、線からの距離帯別の誤りを出しました。returned-in の偏りも出しました。v5の結果と knowledge の記録（node 000120）に収めています。
- **全打球の着地GT**: 作らなくてよいと判断しました。代わりに、線から0.5 m以内100件と対照50件の独立GT（4視点・2人独立・幾何の判定を伏せる）を提案します。作ってはいません。

## 主な実データの数値
- **セルの変化**: 1,646セル。方針なしは #2919 の1,358セルと全件一致し、新しい288セルはすべて幾何候補率です。

  | 方針 | 方針なしから変わったセル | 状態が悪くなったセル |
  |---|---:|---:|
  | default | 487 | 0 |
  | low | 495 | 0 |
  | 下書き除外 | 63 | 0 |

- **default の主なセル**:
  - 終了原因 A: net_error 11/32、out_long 6/32
  - 1stサーブ確率 A 19/19、エース率 A 0/26（complete）
  - 返球されなかった打球 A: 5/13 → 19/43
- **ライン判定（high方針）**:
  - GT終端のアウト15件とイン13件をすべて正しく判定しました（適合率・再現率・F1 1.0、アウトの細分類も15/15）。
  - カバレッジはGT終端アウト0.789、GTサーブ0.828、returned-in 0.701です。
  - 線から0.15 m未満では一度も判定せず、すべて保留でした。
  - low方針では1件食い違い、F1 0.970になりました。clip_041 で、GTはワイド（AI下書き、低確信）、幾何は+1.57 mでインと判定しています。
- **returned-in の偏り**: 返球された着地はアウト判定0%で、89件中84件が線から0.5 m以上でした。それ以外の観測着地は56件で、アウト判定28.6%です。線際の誤りを測る参照には使えません。

## 検証（最終コード）
| 対象 | 件数 | 時間 |
|---|---:|---:|
| analytics 単体テスト | 314 passed | 7.8秒 |
| PostgreSQL 17 結合テスト | 33 passed | 16.2秒 |
| アーキテクチャ境界・Auto境界 | 50 passed | 69.8秒（local_jobs） |
| 69クリップ監査 | 終了値0 | 253秒 |

- コミット時の pre-commit（ruff・mypy）は全コミットで通っています。
- 見つけた2件の修正には、それぞれ回帰テストを足しました。修正を外すと失敗することを確かめています。
- 監査では、方針なしと default の再生成結果が一致しました。
- 検証用の PostgreSQL コンテナは削除しました。

## キャッシュの同一性
analytics だけの変更で、互換manifest（`*_cache_compatibility.json`）は変更していません。post-manifest digest は `fcc5d056…` から `15126dc0…` に変わったため、full-src identity の経路は次回再計算されます。

## 未確認・残っていること
- PR本文は未作成です（合意事項・テスト設計・数値を含めて、#2919 のマージ後に作ります）。CIも待っていません。全リポジトリの pytest は実行していません。
- clip_041 の食い違いは、GT下書きと幾何のどちらが誤りか、人間の映像確認が必要です。
- GTは69点中68点がAI下書きで、評価は1試合だけです。線から0.15 m未満の精度は未評価です。
- knowledge の summary は更新していません（`summary_impact: none`）。GTは評価専用で標準pipelineの構成を変えておらず、線際GTも提案の段階だからです。summary はすでに上限まで2文字（19,998/20,000）でした。
- #2919 由来の `test_statistics_postgres` の再実行テストが5.79秒で、5秒の目安を超えています。
- 既存の判定済み終端経路が打球の率に与える選択バイアスは、指摘だけで変更していません。
- 兄弟ブランチの `0004` が先にマージされた場合は、`down_revision` をつなぎ直す必要があります。

#2919 のマージ待ち