PR #3479 を ready にしました。ブランチは `codex/parent-2750-issue-3478-primary`、push 済みの HEAD は `e16f4d342be0c92045f1814a7f92fa91a7fb3f4c` です。 [PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479)

M5 は A100 で4件のスモーク、64件の4条件、思考・tool call の val 848件を完了しました。M4 と同じ848件を厳格に再採点した結果です。各セルは精度[local path]。

| 由来 | 件数 | 大分類 M4 → M5 | 詳細分類 M4 → M5 |
| --- | ---: | --- | --- |
| 全体 | 848 | 40.32／23.87 → 46.94／26.37 | 18.01／11.46 → 23.90／13.32 |
| `oracle_gt` | 111 | 43.24／21.48 → 51.35／25.78 | 15.32／7.32 → 24.32／9.76 |
| `upstream_pred` | 129 | 48.45／28.27 → 48.45／22.38 | 21.65／16.86 → 23.71／12.42 |
| `web_annotation` | 608 | 38.49／23.46 → 45.89／26.94 | 17.93／13.10 → 23.85／16.08 |

M5 の形式エラー、生成上限到達、プリエンプションは各0件でした。ラベル違反は M4 の83件から67件、棄却は147件から50件に減りました。ピーク VRAM は80,345 MiB、生成速度は336.57 token/秒でした。生出力と指標の SHA-256、実行設定、由来別の指標を knowledge に記録しました。 [比較と実行証拠](https://github.com/Motoki0705/tennis-lab/blob/e16f4d342be0c92045f1814a7f92fa91a7fb3f4c/knowledge/nodes/event_vlm/000038-group-i3478-m5-event-vlm-a0.md)

M5 本番は5.58 GPU時間、先行試行を含む合計は9.66 GPU時間でした。作業セッションの累計は計測時点で108,457,696トークン（キャッシュ入力104,674,048を含む）です。金額は未確認です。比較の範囲は val と seed 0 で、SM 使用率と DRAM 帯域の直接計測値は得られませんでした。

関連 pytest は86件通過・11件スキップ、push 前の規約テストは291件通過しました。pre-commit は通過し、knowledge 901ノードの検証で番号衝突は0件でした。新HEADの CI と Knowledge library は実行中です。Labeler は起動失敗を記録しています。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47495079032) [Knowledge library](https://github.com/Motoki0705/tennis-lab/actions/runs/47495079031) [Labeler](https://github.com/Motoki0705/tennis-lab/actions/runs/47495143743)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}