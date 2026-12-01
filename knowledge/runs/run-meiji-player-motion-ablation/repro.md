# 評価の再現

入力・実行版・時間・成果物のハッシュは [run.json](run.json) と [保存ファイルのチェックサム](evidence-sha256.txt) に記録した。CPU2 threadで設定とmanifestを照合し、比較CLIを実行した。GPUを使う推論と学習は対象外。

## 固定入力

| 比較対象 | 固定物 |
|---|---|
| D0評価manifest | [記録済みmanifest](../run-i2743-player-motion-d0/evaluation-manifest.json)、SHA-256 `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609` |
| 公開v5 manifest | SHA-256 `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7` |
| SMPLのfaces | `ckpt/body_models/smplh/neutral/model.npz`、SHA-256 `a60a7e29d33f09ef1a6352907e2f485e161f471330ca40592764374063e751df` |
| v5 tracking・身体配置S0 trace | v5の保存trackingと [#2823のCPU replay](../run-meiji-body-placement-diagnosis/README.md)。各clipのstageハッシュは幾何参照一覧に記載 |
| testのvalidation固定記録 | [JSON](validation-record-draft.json)、SHA-256 `47e93ff80358a51df17dee35900240b97e19185c481afb22835609c0aab63896` |
| testを実行したコード | HEAD `4004ac4acaf086a8511c62695fb6c29200720387`、`src` 集合SHA-256 `c11bca37007d3062f357b57102946cdade678b6ddf9ea2945fe08f47e60281e8` |

正式な幾何参照は #2874 の契約 `08bff9311183555ade7423b68dea5984672f63fe`。validationではPR途中の `84f671cdb7655c4dc895bd57c301296905057004` を使い、merge commit `5d7932225e3406ab3aa8b82aedba604483d81c2b` の取得後に22配列すべての一致を確認した。testにはmerge版を使った。#2993（`45bca397340cf766a23b3f3a60a038a58fe8faf8`）では `stages.py` のimportを整理した。test実行版と現在版の `heading.py` は同じSHA-256で、`stages.py` の差分はimport箇所に限られる。[validation 22配列](turn5-parity/heading-array-sha256.json) · [merge版との照合](turn5-parity/parity.json) · [現在版のソースハッシュ](run.json)

`reference_heading_rad` はSMPL正面基準の2π周期、little-endian float64。maskはbool（`|b1`）。raw player ID・元frame順のC連続配列で、NaNを `0x7ff8000000000000` に正規化したバイト列のSHA-256と、shape、dtypeを保存した。testの11 clip×2配列は、保存NPZから読戻して全22件一致した。[test 22配列のSHA-256](turn6-test-reference/heading-array-sha256.json)

## 保存済みの実行

| 工程 | ソースまたは照合条件 | ジョブID | 所要秒（wall） |
|---|---|---|---:|
| validationの基準比較 | E0・E1・E2・E4・E5、`d648f56c911a523e465aa224d767ef00ebb12e95` | `20261129T074921Z_508f46443679_i2855-val-baseline` | 1679.069 |
| validationのE6比較 | `dc1e2454fec9629a00b2222a51b51e19ec576d6c` | `20261129T085300Z_9a1e25f9775a_i2855-val-e6` | 493.935 |
| validationの正式mask採点 | 同じ `dc1e2454fec9629a00b2222a51b51e19ec576d6c` と #2874 の参照 | `20261129T085739Z_1e44b71197a3_i2855-val-formal-mask` | 183.783 |
| validation動画8窓 | CPU、同期4視点・E0・E5・E6 | `20261129T093300Z_d591e384d2a3_i2855-val-review-video` | 212.236 |
| validation配列のmerge版照合 | 22/22一致 | `20261130T080353Z_d785515a9240_i2855-val-merged-heading-parity` | 92.612 |
| 固定test比較 | E0・E1・E2・E4・E5・E6、`4004ac4acaf086a8511c62695fb6c29200720387` | `20261130T081540Z_e832bd88a5f9_i2855-frozen-test` | 815.145 |
| testの保存出力を採点・集計 | 比較CLI 1回分の成果物から読戻し | `20261130T084949Z_0a53aa10a96b_i2855-analyze-saved-test-gate-parity` | 229.296 |

testの比較CLI本体は731.953秒。先行後処理はclip 064のstage残差の数値照合で停止した。現行に合わせてfloat32関節座標で投影してから保存精度へ丸めると30/30件で一致し、gateを跨いだ件数は0件だった。採点のペア差にはvalidationと同じfloat64投影を使った。固定した比較CLIの出力を読戻して集計を完了した。[実行・照合の明細](run.json) · [#2855の記録](https://github.com/Motoki0705/tennis-lab/issues/2855#issuecomment-7272717324)

## 保存資料と再生入口

mainの比較CLIではE0・E1・E2・E4・E5を実行できる。E6を追加した `dc1e2454fec9629a00b2222a51b51e19ec576d6c` は歴史的な実験履歴に保持し、標準pipelineとV6ビルダーのキャッシュキーを保つため記録PRでrevertした。取り込み時点のmainと記録branchの `src` 集合SHA-256はともに `03ab0ed93571178619a9915141069bac5b672205435c2557c557b80d08155d1f` で、`src/` と `tests/` の差分は0件。E6を含む固定testの再生には、その実験commitを含む `4004ac4acaf086a8511c62695fb6c29200720387` を使う。[正式レビュー](https://github.com/Motoki0705/tennis-lab/pull/3125#issuecomment-7314299176) · [比較したmainと実装ハッシュ](run.json)

元のrunディレクトリは主checkoutの `.worktree-outputs/parent-2743-issue-2855-primary/validation-2855/`。validationの基準CLIとE6は `baseline/` と `turn3-e6-cli/`、正式採点は `turn3-formal/`。固定設定の選定は `turn3-validation-summary.json` と `turn4-validation-decisions.json` にある。validationの再採点は実行版 `dc1e2454fec9629a00b2222a51b51e19ec576d6c` で `replay/turn3_validation.py` に原本の `--previous`、D0の `--d0`、S0の `--trace`、#2874 HEADの `--reference` を渡し、別の `--output` を指定する。共通の `--benchmark`、`--tracks`、`--faces` は [run.json](run.json) の固定入力。元のvalidationの設定比較・入力・各コマンドは永続出力下のreceiptsを参照する。

testを再生成する場合は、依存を固定した別のworktreeで上記のtest HEADを使う。幾何参照のファイル照合には #2874 の途中HEADとmerge時HEADのGitオブジェクトも必要。必要なら `84f671cdb7655c4dc895bd57c301296905057004` をfetchする。記録PRのcheckoutから `repro.sh` のパスを取得し、testの歴史的checkoutから呼び出す。引数の実パスは [run.json](run.json) に対応する。

```bash
# Historical test checkout (4004ac4acaf086a8511c62695fb6c29200720387)
bash "$bundle/repro.sh" --check-only "$benchmark" "$tracks" "$faces" "$stage_traces" "$stores" "$out"
tl parent-local-jobs start --name meiji-player-motion-replay -- \
  bash "$bundle/repro.sh" "$benchmark" "$tracks" "$faces" "$stage_traces" "$stores" "$out"
```

`--check-only` は設定・コード・固定入力の照合で終了する。フル実行では新しい出力ディレクトリに参照を固定し、比較を1回行い、保存済み比較結果から採点・集約する。元のtestは `turn6-test-cli/`、参照は `turn6-test-reference/`、採点は `turn6-test-scored/` にある。今回の数値は上表の歴史的実行の成果物を使用した。[再生スクリプト](repro.sh) · [test集計](turn6-test-summary.json)
