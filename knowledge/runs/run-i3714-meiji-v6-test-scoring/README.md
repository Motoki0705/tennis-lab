# 明治 V6 の test の1回限りの採点

[#3808 の全段再計測](../run-i3808-meiji-v6-remeasurement/README.md) で train の47クリップから導出して固定した保留方針（確定に戻す正解率90%以上、使わない70%未満、最小10件）を使い、test の11クリップを1回だけ採点した。対象は `reviewed_sequence` と `auto`。採点は人間の指示（[親 issue の記録](https://github.com/Motoki0705/tennis-lab/issues/3714#issuecomment-7505390006)）を受けて行った。

## 条件

- DB は #3808 の再計測で作った専用コンテナ `tennis-lab-3714-3808-main-rules-v6`。取り込み直しはしていない。入力は旧配置の `multiview-v6`（manifest `24d1c297…c955`）、終了原因 GT は `3fec98d7…42a5`。
- コマンドは `facts audit --policy <方針> --score-test <方針の SHA-256>`。DB の `fact_test_score_receipts` に予約を書き、同じ入力構成の2回目を拒否する。両構成とも `completed` になった。 [DB の受領記録](measured/database-receipts.jsonl)
- 実行した checkout は `afffd2e157fe3cccf0b3b9a19b97ccff9479209e`。`c22e5708c31befde5fb0b427cbb090753d3e8b6d` との間で `src/tennis_scene/analytics`、`src/tasks/event_vlm`、`scripts/prepare_meiji_v6_analytics.sh`、`src/tennis_web/deployment` に差分はない。
- 採点の直前に、`--score-test` を付けない同じコマンドを実行し、監査と読み出し比較の SHA-256 が #3808 の出力（`8986b41d…`、`e2b31cf1…`、`d5533645…`、`386282a2…`）と一致することを確かめた。
- `reviewed_sequence` と `annotated_sequence` は同じ DB で同じ取り込み構成（`annotated_sequence`）を共有し、予約は取り込み構成ごとに1回。`annotated_sequence` の方針は採点していない。
- 方針・規則・閾値は採点の後に変更していない。val は方式の決定にも使った開発データ。

## 結果

確定した事実（厳格の読み出し）の誤りは、両構成とも test で0件だった。

| 構成 | split | 確定 | 照合できた確定 | 誤り | 保留 | 照合できた保留の予測 | 正解 |
|---|---|---:|---:|---:|---:|---:|---:|
| reviewed_sequence | train | 4,850 | 737 | 3 | 823 | 46 | 40 |
| reviewed_sequence | val | 1,270 | 246 | 0 | 199 | 17 | 13 |
| reviewed_sequence | test | 1,140 | 236 | 0 | 224 | 13 | 10 |
| auto | train | 2,575 | 709 | 5 | 2,008 | 375 | 366 |
| auto | val | 686 | 223 | 1 | 558 | 96 | 95 |
| auto | test | 578 | 217 | 0 | 449 | 89 | 86 |

読み出しごとの採用数と誤り（test）。

| 構成 | 読み出し | 採用 | 照合できた件数 | 誤り |
|---|---|---:|---:|---:|
| reviewed_sequence | 厳格 | 1,140 | 236 | 0 |
| reviewed_sequence | 教師 | 1,145 | 241 | 2 |
| reviewed_sequence | 実用 | 1,234 | 249 | 3 |
| auto | 厳格 | 578 | 217 | 0 |
| auto | 教師 | 687 | 298 | 2 |
| auto | 実用 | 708 | 306 | 3 |

test の11点の勝者は、`reviewed_sequence` で9点が確定（9点とも得点台帳と一致）、2点が保留（予測は2点とも一致）。`auto` で5点が確定（5点とも一致）、6点が保留（予測が出た5点はすべて一致）。 [種類・split 別の表](measured/by-kind.csv) [集計](measured/summary.json)

### 方針が確定に戻した保留（教師の読み出しに入る分）

| 構成 | 種類 / 保留理由 | train | val | test |
|---|---|---:|---:|---:|
| reviewed_sequence | score_after / multiple_candidates | 12/12 | 2/2 | 2/3 |
| reviewed_sequence | score_before / multiple_candidates | 12/13 | 3/3 | 1/2 |
| auto | contact_kind / contact_probable | 303/307 | 84/85 | 69/69 |
| auto | score_after / score_after_unresolved | 20/21 | 4/4 | 5/6 |
| auto | score_before / score_before_unresolved | 26/27 | 3/3 | 5/6 |

教師の読み出しの誤りは、両構成ともスコアの2件（同じ1点の得点前と得点後）。`reviewed_sequence` は `clip_040`、`auto` は `clip_053` で、どちらも上流の理由は `score_uncertainty_propagated`。実用の読み出しの3件目は、`clip_004` のライン際の着弾（予測 `out_long`、参照 `in`）で、両構成に共通する。 [test の不一致6件](measured/test-mismatches.json) [方針の群ごとの表](measured/policy-groups.csv)

## 考察

- 確定の規則は test でも誤りを出さなかった（照合 236件と217件）。train・val で規則を調整した後の初見のデータでの結果である。
- `auto` の `contact_kind / contact_probable` を確定に戻す方針は、test でも 69/69 で成り立った。
- スコアを確定に戻す方針は、test の正解率が train より低い（`reviewed_sequence` は合計 3/5、`auto` は 10/12）。誤りは各構成1点で、得点前と得点後の2記録に数えられる。test の照合件数は方針の最小件数10件より少なく、この差から方針の良否は結論できない。スコアの保留は、前後のポイントの不確かさが伝わる（`score_uncertainty_propagated`）ので、1点の誤りが複数の記録に及ぶ。
- test の結果で方針を変えると test は検証データでなくなる。方針を見直す場合は、別の試合のデータで検証する。

## 再現

採点そのものは DB の予約により再実行できない。保存した監査と読み出し比較から表を作り直す。

```bash
bash knowledge/runs/run-i3714-meiji-v6-test-scoring/repro.sh
```

監査の全文（約1 MB）と場面データ（`scenes.json`、各約40 MB）は bundle に含めず、SHA-256 を [記録](measured/full-outputs-SHA256SUMS.txt) した。監査の SHA-256 は DB の受領記録の値と一致する。bundle には、監査のうち集計に使う群の表を [構成ごとに](measured/reviewed_sequence-audit-groups.json) 収めた。
