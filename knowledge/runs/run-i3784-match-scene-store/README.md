# 試合内のscene storeへの移行

既存の採用中exportとその依存鎖を試合ごとのscene storeへ移した。
上流・採用中export・切り出し動画の35,791ファイルを移行前に照合した。
移行先の69クリップの読み込みに成功し、選手ID以外の2,484配列のSHA-256が一致した。
選手ID276行は自動連結のサイドカーと照合した。
試合内の36,599ファイルに対するmanifestおよびSHA256SUMSの生成と照合が成功した。

## 再現の入力

旧配置を読むコードと自動連結の再現はソースの固定版 `2b0e7d45d29b208bf6b7c64520c83477de53348d`
で実行する。移行と新配置の照合は実装のcheckoutから実行する。
旧公開版のmanifest、元の自動連結文書、上流の検出・pose・外観特徴・骨格候補・追跡、
共有コートの固定値は `run_migration.sh` に記録した。
`migrate_scene.py` の引数に同じSHA-256で照合済みの入力を指定すれば、別の作業ディレクトリでも実行できる。
開始時の試合には登録済みのクリップ映像と人・AIの注釈を用意する。

実装のcheckoutでは以下を実行する。`identity-scores.json` はソースの固定版で
`replay_links.py` に `run_migration.sh` と同じ採用済みexport、自動連結、観測の入力を渡して作る。
移行の再現には、sceneの保存を始める前の試合入力を用意する。

```bash
run=knowledge/runs/run-i3784-match-scene-store
receipt=outputs/scene-store-preflight
match=data/tennis_multiview/matches/match_001
mkdir -p "$receipt"
export PYTHONPATH="$PWD"
.venv/bin/python "$run/check.py"
.venv/bin/python "$run/verify_bytes.py"
bash "$run/run_migration.sh" --apply
.venv/bin/python -m src.tennis_scene.match_manifest generate "$match"
.venv/bin/python -m src.tennis_scene.match_manifest verify "$match"
.venv/bin/python "$run/verify_migration.py" "$match" \
  "$receipt/migration-result.json" "$receipt/identity-scores.json"
.venv/bin/python "$run/audit_migrated_store.py" "$match"
```

### 既存の試合ストアの作り直し

現在の試合manifestのSHA-256を `PREVIOUS_MATCH_MANIFEST_SHA256` に指定する。
最初のコマンドで書き込み量を見積もる。作り直しは5 GBを上限とし、保存済みの配列・動画・採用済みNPZをハードリンクで再利用する。
試合形式の注釈・評価は入力として扱う。作成するストアにはディスク上のイベント注釈のSHA-256を記録する。

```bash
bash "$run/run_migration.sh" --replace-manifest-sha256 "$PREVIOUS_MATCH_MANIFEST_SHA256" \
  --evidence "$receipt/relocation-plan.json"
bash "$run/run_migration.sh" --replace-manifest-sha256 "$PREVIOUS_MATCH_MANIFEST_SHA256" \
  --apply --evidence "$receipt/relocation-result.json"
.venv/bin/python -m src.tennis_scene.match_manifest verify "$match"
.venv/bin/python "$run/verify_migration.py" "$match" \
  "$receipt/relocation-result.json" "$receipt/identity-scores.json"
.venv/bin/python "$run/audit_migrated_store.py" "$match"
```

新規書き込みは見積もり74,539,605バイトに対して65,685,135バイト、1,003ファイルだった。
`SHA256SUMS` を含む試合の総ファイル数は36,531から36,600、見かけの合計は145,835,053,672から145,835,271,805バイト、
リンク数1のバイト合計は38,622,877,383から38,622,971,536になった。
今回増えた69パスは、2D位置注釈の座標の有無を現行の読み手で取り出した配列である。既存の座標・状態・可視性の配列は
69クリップで現在の入力と照合し、既存ファイルからそのまま再利用した。有無の配列は同一内容を共有したため物理ファイルは20個だった。
AI注釈138、人の注釈4、評価3ファイルのSHA-256が作業前後で一致した。前回の受入DBに記録したイベント注釈69件のハッシュとも一致した。
[容量の実績](evidence/restored-storage.json) · [注釈と評価のSHA-256](evidence/restored-input-sha256.json)

`multiview_scene_inputs` の両方の `pins` は69クリップで現行の生成キーと一致した。固定済みの元インデックスから
`legacy_scene` を復元し、対応するcomponentと依存鎖をたどれるようにした。初回から増えた5,368ファイルはこの参照鎖のための
344記述と5,024配列で、採用済みexportは各クリップ1本だった。記録した再構成のJSON・YAML 3,407件で旧収録名・公開版名・旧ID・絶対パスの該当は0。
componentの外側とpayloadのキーも現行の型に合った。来歴の差は、移行元のartifact IDとハッシュ、試合内で参照をたどるため
pose・trackingのidentityに追加した依存、当時の外部ボール取り込みが参照した生成世代をハッシュで記録する項目である。
レビュー修正では、見積もり27,268,433バイトに対して設定69件、完成マーカー69件、目録2件の
合計140ファイル・18,413,963バイトを書き込んだ。総ファイル数は作業前後とも36,600で、保存済みの配列と採用済みNPZを再利用した。
69クリップの展開済み設定は現行writerと同じスキーマで、元シーンから上流配列までの参照を通常の目録生成・検証で照合した。
注釈と評価の145ファイルは前回記録したSHA-256と再び一致した。
`--evidence` は試合・移行元の外にある新規パスを指定する。既存ファイルや別名経由で入力を指すパスは拒否する。
[入力参照の対応](evidence/restored-input-pins.csv) · [記述の検査と来歴の差](evidence/restored-store-audit.json) · [レビュー修正の実測](evidence/review-repair.json)

## Web統計の基準

固定基準のソースは `224c2fbd1ad622216d2773f963e8182a0fff0cfb` で、集計v18を使用した。
旧配置のまま今回の分岐元で再構築した集計v19は同じ3,412セルを持ち、うち727セルの値が変わった。
S3ペア割当は `s3_court_pairs.v1` の421行から `s3_court_pairs.v2` の253行になった。
S4の330行は `s4_geometry.v4` から `s4_geometry.v5` に変わった。
69ポイントの得点側と終了原因は一致した。
mainの `17e6ea2d4` と `69386f0ad` は事実台帳からの統計を導入し、
`bc2f9a963` はS3のペア割当の短い欠測区間を扱い、`ea2cbd9c2` はS4の接触位置を局在化した。
`d5f7473b3` はmainの得点・幾何と事実台帳の集計を統合した。
固定基準のハッシュは既存の `run-match-input-migration/web-baseline-sha256.txt` による。
`evidence/baseline-version-delta.json` に値が変わった指標ごとの件数と、区間・分子・分母・状態の件数を記録した。
`trace_web.py` は位置推定と公開一覧の入力テーブル、行範囲、投影版を実DBからたどる。

## 過去の固定評価の再現

過去の明治固有の入力読者と、専用の再現テストはソース固定版に対応する。
同版の `knowledge/runs/run-i3390-match-sequence-ablation/`、
`knowledge/runs/run-i3391-match-sequence-robustness/`、
`knowledge/runs/run-i3449-sequence-error-propagation/` を使う。

| 固定版のテスト | 移行後の検証 |
| --- | --- |
| `test_sequence_degraded_inputs.py` と `test_degradation.py` の実験runner部分 | 固定版の実験試行を再現する。現行の接触時刻・観測のホールドは `test_contact_timing.py` と `test_degradation.py` で検証する |
| `test_sequence_assessment.py` と `test_sequence_recovery.py` | 固定版でC23の評価対象の分離、選択・再開条件とメモリ制約を検証する |
| `test_sequence_postgres.py` のC23実験runnerと開発専用DBビュー | 固定版で `test_development_reader_cannot_select_held_out_reference` を含む検査を再現する。現行の試合入力で得点参照から独立した比較、接触証拠、保存後の世代照合を検証する |
| 旧ベンチマークのイベント読者と取り込み | `test_ingest.py` と `test_ingest_postgres.py` が試合内の接触証拠、スコア、依存と入力改変の拒否を確かめる |
| 固定版の選手追跡注釈とregistry公開 | 自動連結の読者を `test_identity.py` と `test_annotated_sequence.py` で検証する。旧注釈への変換テストは固定版で再現する |
| 外観特徴を用いた選手連結 | 本番と共用するdescriptor計算は `test_saved_descriptors.py` で検証する |

ソースの固定版で次の21件を実行し、5.96秒で合格した。固定版の `uv.lock` に
対応する依存を利用する。

```bash
.venv/bin/python -m pytest -n 0 -q \
  tests/unit/knowledge/test_sequence_assessment.py \
  tests/unit/knowledge/test_sequence_recovery.py \
  tests/unit/knowledge/test_sequence_degraded_inputs.py
```

## 同じ集計実装での比較

移行直後は、分岐元のv19で旧配置と新配置を構築し、作業ツリーで検証した。比較した両方の `match_sequence_runs.source_head` は分岐元を示す。
入力来歴の比較は、検証時の実装差分と新規コードの内容に加え、
位置推定およびWeb投影に実際に渡した入力を記録した。

3,412セルの値、区間、分子、分母、状態、推定区分、bin版と確認根拠が一致した。
主要14表の行数と行IDはすべて一致した。差分に試合・クリップ・ポイントのID、
ソースの相対パス、来歴のハッシュ、試合IDから合成する一覧タイトルが含まれる。
ポイントキー69件はスコープの変更だけで対応する。

公開一覧の23入力テーブルは存在、行ID、シーン形式が一致した。
投影版を構成する項目のうち選手観測の文書ハッシュが変わった。
位置推定の23入力テーブルのうち9テーブルは集計入力をバイト単位で再構成でき、
14テーブルは来歴または参照スコープが変わった。構成項目と比較結果を
`evidence/web-candidate-vs-control.json` に記録した。

新配置から専用PostgreSQLに再構築し、認証済みWeb APIの統計3,412セルを保存済み統計と照合した。
得点側69件、サーブ94試行、位置1,580行を確認した。位置・ショット・サーブの条件付き集計、
ショットとサーブの軌道を照合した。独立ジョブの終了値は0で、所要は265.675秒だった。
[取り込み前のWeb API照合結果](evidence/web-api.json)

## mainを取り込んだ後の照合

`e58e4c47162b631d6cc82d473b1b897a36b57d5e` の変更なしcheckoutで旧配置の対照を構築した。
復旧した注釈を固定した `2730804f487ee2f7573cdba2ba6d561ad34a36e9` の新配置と、統計3,412セルの値・区間・分子・分母・状態・推定区分・bin版・確認根拠、
主要14表の行数と行ID、公開一覧の入力テーブル23件の有無と行IDが一致した。対照は266.579秒、ストア更新・検証、新配置のAPI照合と3構成のQA生成を含むジョブは3,120.179秒だった。両方の終了値は0だった。
公開一覧のタイトルは `match_001`。APIで得点側の一致69件、終了原因の一致26件と保留43件、サーブ94試行、位置1,580行を確認した。
位置推定の入力23表のうち9表はバイト単位で一致し、14表で参照先や来歴が変わった。
`match_sequence_runs.source_head`、入力ピン、入力・結果ハッシュおよび23表を項目ごとに照合した。
公開一覧の投影版の構成要素は、選手観測を指す文書のハッシュが変わった。
固定v18基準との差727セルも、このmainの旧配置対照で再現した。
[同一mainの比較](evidence/web-latest-verified-vs-control.json) · [固定基準との差](evidence/web-after-main-control-vs-fixed.json) · [API照合](evidence/web-latest-verified.json)

レビュー前の実装 `37e4e181622669c6ca3cf8730cb44cada7244024` では、移行時の実装と保存・読込コードを照合した。
試合目録のコマンド入口を分けた後も、当時の生成・検証ライブラリの構文木は一致した。
レビュー修正後は更新した目録で生成・検証を実行した。 [レビュー前のstore照合](evidence/store-code-parity.json) · [更新後の目録](evidence/manifest-verify.json)

### マージ後の確認

マージ済みmain `37a95d577e7652db01e98c88579e83bb662b190c` のcheckoutで
`.venv/bin/python -m src.tennis_scene.match_manifest verify data/tennis_multiview/matches/match_001` を実行した。
36,599ファイルのSHA-256と元シーンまでの依存鎖が一致し、目録のSHA-256は
`da5fda32774e7668c3976230e737b2911572c994a5a331704d1383529cc6bf6d` だった。
`verify_migration.py` で標準APIの読み込み69件と自動連結276行を再確認した。
`audit_migrated_store.py` で保存文書3,407件、展開済み設定69件、元シーンの参照69件を照合し、
注釈・評価145ファイルのSHA-256も以前の記録と一致した。読み取り専用ジョブは1,021.602秒、終了値0だった。

Web構築・検証と集計の実測版 `2730804f487ee2f7573cdba2ba6d561ad34a36e9` からの差分を
`git diff --exit-code` で確認した。`src`、`scripts`、`config`、`configs`、`pyproject.toml`、`uv.lock`
の変更は0件で、試合目録も実測時と同一だった。このため統計3,412セルと主要14表の行数・行IDの比較には既存の実行結果を使った。
[マージ後の照合](evidence/post-merge-main.json)

### Web用DBと3構成の再現

実装のcheckoutを起点に、対照に使うmainのcheckoutを `OLD_CHECKOUT`、
旧配置の固定済み選手観測ファイルを `C16_PLAYER` に指定する。
先行基準と同じ条件で比較するため、対照と候補の両方を `--no-fact-policy` で生成する。
出力に表示されたディレクトリを `OLD_RECEIPTS` と `NEW_RECEIPTS` に指定して比較する。

```bash
bash "$run/rebuild_web.sh" "$OLD_CHECKOUT" "$match" "$receipt/web-control" --no-fact-policy "$C16_PLAYER"
VERIFY_MATCH_API=1 bash "$run/rebuild_web.sh" . "$match" "$receipt/web-candidate" --no-fact-policy
.venv/bin/python "$run/compare_web.py" "$OLD_RECEIPTS" "$NEW_RECEIPTS" > "$receipt/comparison.json"
```

比較コマンドは来歴を含む差分があれば終了値1を返す。統計値の比較は `metric_cells`、
主要表は `tables`、Webの投影と位置推定の入力は `inputs` および
`tables.published_match_summaries.inputs` で照合する。
開発依存は `uv.lock` で同期済みの環境を使う。PostgreSQLは試行ごとに専用コンテナを作る。

`prepare_match_analytics.sh --complete` の実データ実行は
`2730804f487ee2f7573cdba2ba6d561ad34a36e9` で終了値0だった。
すべての構成で69クリップを処理し、生成内容を `outputs.sha256` に照合した。
Auto設定は固定したコピーを使用し、コピー、入力ピン、Auto監査、方針、統計の来歴のSHA-256が一致した。

| 構成 | 統計セル | train QA | val QA |
| --- | ---: | ---: | ---: |
| reviewed_sequence | 3,412 | 1,494 | 400 |
| annotated_sequence | 3,304 | 1,494 | 400 |
| auto | 3,304 | 807 | 224 |

[生成コマンド](../../../src/tennis_scene/analytics/README.md#audit-the-fact-ledger) · [3構成の出力ハッシュ](evidence/web-three-configurations.json)

同梱した配列、統計と主要表、3構成の実行結果の件数と照合内容は
`.venv/bin/python knowledge/runs/run-i3784-match-scene-store/verify_receipts.py` で検査できる。

## 受入版の回帰テスト

レビュー前の `37e4e181622669c6ca3cf8730cb44cada7244024` では、試合形式のfixtureでPostgreSQLとWeb APIの回帰38件が190.51秒で合格した。
対象は `test_identity_postgres.py`、`test_ingest_postgres.py`、`test_outcome_gt_postgres.py`、
`test_statistics_postgres.py`、`test_read_api.py`、`test_sequence_api.py`。コミット時のpre-commitも通った。
レビュー修正の `2730804f487ee2f7573cdba2ba6d561ad34a36e9` では、目録・準備スクリプト・固定幾何・パイプラインキャッシュ・
Blender出力・擬似注釈・注釈付き時系列・マルチビューCLIの51件が21.51秒で合格した。
変換時の証跡出力を検査する `PYTHONPATH=. .venv/bin/python "$run/test_migrate_evidence.py"` の2件が0.018秒で合格した。
開発依存を含む環境で独立ジョブとして実施した `.venv/bin/python -m scripts.ci_metrics.prepush` は425件が合格し、終了値0、所要272.05秒だった。

[版名・旧パスの検索結果](evidence/legacy-path-scan.txt) · [残る行の用途](evidence/legacy-path-explanations.md)

## 学習用の固定入力

旧クリップIDの対応を使う3箇所と、それぞれが読む固定入力を記録した。 [学習用入力](training-inputs.md)
