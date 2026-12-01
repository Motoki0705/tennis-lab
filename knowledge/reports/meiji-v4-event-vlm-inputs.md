# 明治V4の詳細イベント分類用候補

[#3135](https://github.com/Motoki0705/tennis-lab/issues/3135) の入力データを固定するため、coverage-r2 Shared seed 42 の確率を明治 multiview-v4 の採用注釈と照合した。保存済みのtest 11本と再推論の確率は全要素で一致し、新たに推論したtrain・valを含めた69本のSHA-256と46,228フレームの確率を確認した。上流は [#2712のL対照](https://github.com/Motoki0705/tennis-lab/issues/2712) と同じepoch 5の融合重みを使った。

| split | clip | oracle | 上流候補 | TP | 誤分類 | 重複 | 時刻ずれ | その他FP | FN | 採点対象外 | 非TP割合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 47 | 414 | 489 | 379 | 2 | 0 | 11 | 15 | 34 | 82 | 28/407（6.88%） |
| val | 11 | 111 | 129 | 97 | 0 | 0 | 1 | 4 | 14 | 27 | 5/102（4.90%） |
| test | 11 | 95 | 109 | 82 | 0 | 0 | 4 | 1 | 13 | 22 | 5/87（5.75%） |
| 合計 | 69 | 620 | 727 | 558 | 2 | 0 | 16 | 20 | 61 | 131 | 38/596（6.38%） |

一次照合はクラス別・元フレーム±2の1対1。非TP割合の分子は誤分類・重複・時刻ずれ・その他FPの合計、分母はこれにTPを加えた採点対象候補数。FN一覧は誤分類と時刻ずれで参照された未照合GTも保持する。trainのoracle 414件には `uncertain` 1件が含まれる。trainの上流予測は検出器が学習に使った映像への推論なので、実運用に対して楽観的な評価条件である。

採点対象外131件は、V4除外注釈の前後2フレームにある未照合候補122件（train 78、val 24、test 20）と、注釈のcoverage外の未照合候補9件（4、3、2）。除外注釈への近接を先に判定し、元のevent IDと除外理由をたどれるようにした。採用済みの既知接触はcoverageにかかわらず一次照合の対象に含む。

## 固定入力と再現

- multiview-v4 manifest SHA-256 は `8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c`。
- 上流確率manifest SHA-256 は `2ff8014a52db5b40cb1b0b161326dcbe9a017138b72b8bb5e31dc914f4bef083`。推論実行HEADは `25bf8e0d0a7da9a79fc5520e3df12c91816a9fec`。共有queueの実行IDは `0-8203862266588410024_2026-12-01T15-08-53-411589975Z_447244_i3135-coverage-r2-shared-s42`。
- 版付き保存先は `data/event_vlm/meiji-v4-short-windows-v1`。候補ごとの判定とFNは `matches.json`、入力確率とpinは `upstream/`、窓長を決めた実測は `context.json` に対応する。生成とSHA-256照合の手順は [Event VLM README](../../src/tasks/event_vlm/README.md#生成と検証) を参照。

完全版は実行HEAD `0ee9a5022c23c92e6b38ca9cb61ed0095ffc6ed2` のローカルジョブ `20261201T153442Z_78e68ee7cbc1_i3135-v4-windows` で生成した。全1,347窓の媒体を、範囲が同一の映像を共有して4,392本のMP4に保存した。媒体は23,985,254,401バイト、版ディレクトリ全体の見かけ容量は23,991,719,397バイト。生成は1,089.46秒、4,536ファイルの `sha256sum -c` は37.71秒で終了した。

| 完全版の記録 | SHA-256 |
| --- | --- |
| `manifest.json` | `f01cd378bdf29a3e438995113c8fb546406f1adca476ba28c24ffe6baad4699f` |
| `SHA256SUMS` | `5277985679c694b8d1b36273ec0b6752b61347da872fe81d3bd6edcfd845d521` |
| `matches.json` | `632c127b62c0e090e7a8d66d93ac95ceb972764a4b05ae46f859f2b2dfee12be` |
| `context.json` | `1cccf838f575cd8973d4b8faebfc64d2fc2f28a244fce95b39b4a4eb7d7aa64f` |
