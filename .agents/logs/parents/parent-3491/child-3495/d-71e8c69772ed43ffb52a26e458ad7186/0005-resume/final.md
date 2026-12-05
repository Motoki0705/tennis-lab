E005 を `codex/parent-3491-issue-3495-e004` の `273fa30b8daf13c5148abd7e798f5169c5e02cba` に push しました。**k=2 で、参照範囲と交わらなかった12セルがすべて回復しました。** 一方、無介入と劣化を合わせた比率区間の幅の中央値は、両モードとも100ポイントに広がりました。[コミット](https://github.com/Motoki0705/tennis-lab/commit/273fa30b8daf13c5148abd7e798f5169c5e02cba) · [CI 実行中](https://github.com/Motoki0705/tennis-lab/actions/runs/47459733915)

### Train の計測結果

| 終端モード | k | 参照と交差 | 参照範囲を全包含 | 比率幅 中央値／最大 | 件数幅 中央値／最大 | 最大秒 | ピーク RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `unconstrained` | 0 | 764/770 | 748/770 | 73.3／100 pt | 22／34 | 11.154 | 1,040,008 KiB |
| `unconstrained` | 1 | 764/770 | 756/770 | 91.3／100 pt | 24／35 | 12.620 | 1,040,008 KiB |
| `unconstrained` | 2 | 770/770 | 764/770 | 100／100 pt | 25／36 | 13.994 | 1,040,008 KiB |
| `match_complete` | 0 | 764/770 | 748/770 | 71.8／100 pt | 21／34 | 9.746 | 1,040,028 KiB |
| `match_complete` | 1 | 764/770 | 756/770 | 86.7／100 pt | 23／35 | 10.213 | 1,040,028 KiB |
| `match_complete` | 2 | 770/770 | 764/770 | 100／100 pt | 25／36 | 10.420 | 1,040,028 KiB |

無介入、B5 全条件、E4 ±1フレームでは、各 k で各条件55/55セルが参照と交わりました。E4 ±2フレームは、両モード・全 seed で k=0・1 が53/55、k=2 が55/55でした。台帳の47点に対し、seed 42・43・44 の k=2 の区間はそれぞれ **42–47点、43–47点、43–48点**でした。[条件別の包含率・幅・計算資源](https://github.com/Motoki0705/tennis-lab/blob/273fa30b8daf13c5148abd7e798f5169c5e02cba/outputs/e005/summary.csv) · [回復したセル](https://github.com/Motoki0705/tennis-lab/blob/273fa30b8daf13c5148abd7e798f5169c5e02cba/outputs/e005/recoveries.csv)

参照が範囲になったのは18セルです。サーブ番号や結果が未確定の8点がサービス系6セルに、参照の終了原因と台帳の勝者が食い違った `clip_006` が終了原因別の12セルに影響しました。各セルの原因、点、試行番号、フレーム、確認状況を一覧にしました。[参照範囲の根拠](https://github.com/Motoki0705/tennis-lab/blob/273fa30b8daf13c5148abd7e798f5169c5e02cba/outputs/e005/reference_ranges.csv)

### 選手・コーチ向けの表示例

無介入・`match_complete` の train、k=0 の実測です。「未確定」は、その指標への寄与が経路によって変わるクリップ数です。ゲーム率には対象ゲーム数を併記します。

| チーム・指標 | 確定点のみ | 経路上の範囲 | 未確定 |
|---|---:|---:|---:|
| A サービス得点率 | 33.3%（5/15） | 28.6–52.4% | 6 |
| A リターン得点率 | 42.1%（8/19） | 38.5–46.4% | 7 |
| B サービス得点率 | 57.9%（11/19） | 53.6–61.5% | 7 |
| B リターン得点率 | 66.7%（10/15） | 47.6–71.4% | 6 |
| A サービスゲームのキープ率 | 0%（0/1ゲーム） | 0% | 0 |
| B ブレーク率 | 100%（1/1ゲーム） | 100% | 0 |
| A ダブルフォルト数 | 0件 | 0–1件 | 1 |
| B ダブルフォルト数 | 0件 | 0–3件 | 2 |

k=0 は E004 の1,624セルを再現しました。主・副指標も両モード・28条件で一致し、E4 の正解経路欠落5条件が残っています。テスト23件、Ruff、mypy、pre-commit を通過しました。[実行コマンド](https://github.com/Motoki0705/tennis-lab/blob/273fa30b8daf13c5148abd7e798f5169c5e02cba/outputs/e005/run.sh) · [全4,872区間](https://github.com/Motoki0705/tennis-lab/blob/273fa30b8daf13c5148abd7e798f5169c5e02cba/outputs/e005/intervals.csv) · [出力7点の SHA-256](https://github.com/Motoki0705/tennis-lab/blob/273fa30b8daf13c5148abd7e798f5169c5e02cba/outputs/e005/sha256.txt)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}