# 明治V4の詳細イベント分類用候補

[#3135](https://github.com/Motoki0705/tennis-lab/issues/3135) の入力データを固定するため、coverage-r2 Shared seed 42 の確率を明治 multiview-v4 の採用注釈と照合した。保存済みのtest 11本と再推論の確率は全要素で一致し、新たに推論したtrain・valを含めた69本のSHA-256と46,228フレームの確率を確認した。上流は [#2712のL対照](https://github.com/Motoki0705/tennis-lab/issues/2712) と同じepoch 5の融合重みを使った。

| split | clip | oracle | 上流候補 | TP | 誤分類 | 重複 | 時刻ずれ | その他FP | FN | 採点対象外 | V4の非TP割合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 47 | 414 | 489 | 379 | 2 | 0 | 11 | 16 | 34 | 81 | 29/408（7.11%） |
| val | 11 | 111 | 129 | 97 | 0 | 0 | 1 | 4 | 14 | 27 | 5/102（4.90%） |
| test | 11 | 95 | 109 | 82 | 0 | 0 | 4 | 2 | 13 | 21 | 6/88（6.82%） |
| 合計 | 69 | 620 | 727 | 558 | 2 | 0 | 16 | 22 | 61 | 129 | 40/598（6.69%） |

一次照合はクラス別・元フレーム±2の1対1。共通の `score_clip` では train/val/test のFPは105/28/25件。V4の非TP割合の分子は誤分類・重複・時刻ずれ・その他FPの合計、分母はこれにTPを加えた採点対象候補数。FN一覧は誤分類と時刻ずれで参照された未照合GTも保持する。trainのoracle 414件には `uncertain` 1件が含まれる。trainは検出器が学習に使った映像への推論で、実運用に対して楽観的な評価条件である。

採点対象外129件は、診断後に残った同種別の除外注釈の近傍118件（train 76、val 23、test 19）と、注釈coverage外11件（5、4、2）。clip_011 f1078 のshotとclip_043 f242 のshotは、近傍に別種別の除外注釈があり、両方ともFPに残った。clip_000 f348 のbounceは、共通採点ではFP、V4集計では同種別除外注釈e008の近傍として採点対象外。近傍のID・元kind・フレームから注釈の除外理由をたどれる。

## 固定入力と再現

- multiview-v4 manifest SHA-256 は `8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c`。
- 上流確率manifest SHA-256 は `2ff8014a52db5b40cb1b0b161326dcbe9a017138b72b8bb5e31dc914f4bef083`。推論実行HEADは `25bf8e0d0a7da9a79fc5520e3df12c91816a9fec`。共有queueの実行IDは `0-8203862266588410024_2026-12-01T15-08-53-411589975Z_447244_i3135-coverage-r2-shared-s42`。
- 改訂版の保存先は `data/event_vlm/meiji-v4-short-windows-v2`。判定とFNは `matches.json`、入力確率とpinは `upstream/`、trainだけを使った窓長の根拠は `context.json`。前2秒・後3秒の範囲を採用し、旧版と同じ候補時刻から切り出す。再現コマンドは [Event VLM README](../../src/tasks/event_vlm/README.md#生成と検証)、改訂版の実行証拠は [PR #3187](https://github.com/Motoki0705/tennis-lab/pull/3187) を参照。
