[draft PR #3477](https://github.com/Motoki0705/tennis-lab/pull/3477) を作成しました。HEAD は `35fe95529db7c31462418cdcbab268bacdcda430`、base は #3388 の `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` です。

関連 pytest 47件、固定資産を使った CPU 検証9件、pre-commit、push 前の規約テスト286件が通過しました。固定 M1〜M4 で評価と SFT のプロンプト token が一致し、nullable 引数が JSON の `null` に戻ることを確認しました。[CI は起動済み](https://github.com/Motoki0705/tennis-lab/actions/runs/47257189082) です。別ワークフローの [PR labeler は起動時に失敗](https://github.com/Motoki0705/tennis-lab/actions/runs/47257188838) しました。

M1 は OneVision に公式 Qwen3.5 のツール形式を組み合わせ、Outlines で制約します。M2〜M4 は既存の連続バッチ経路で、vLLM 0.34.0 の `qwen3_coder` が作る名前指定の文法を `SamplingParams.structured_outputs` に渡します。M4 思考の制約は `<[local path]>` の後だけに効く設定です。API 経由との速度差と、実モデルでの制約発動は未計測です。

| 順序 | A100 排他ジョブ `-n 1` | 所要の目安 |
|---|---|---|
| 1 | M4 非思考の tool call を4件 | 起動約9分＋推論 |
| 2 | M4 非思考の tool call・質問明確化を各64件 | 自由生成の実績は起動込み約10.5分。条件が一致すれば LSF 3493 を対照に再利用 |
| 3 | M1〜M3 の自由生成・tool call を各64件。M2 は質問明確化も実施 | 過去の準備・推論時間から計約10分＋起動7回 |
| 4 | M4 思考の tool call を64件 | 旧4件からの外挿で約86分＋起動。新設定での所要は未確定 |

M4 思考は #3388 と同じ `xhigh`、同時8件、バッチ上限16,384、生成上限65,536、コンテキスト69,632、MTP 無効、base seed 0 からの候補別 seed を使います。[#3388 の実測と設定](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7399324882) · [過去の所要](https://github.com/Motoki0705/tennis-lab/issues/3470#issuecomment-7398371310)

GPU 使用は0です。#3388 の測定順を踏まえ、M4 非思考の4件を開始する時点を親に判断してもらう段階です。64件の比較結果、生出力・指標の SHA-256、knowledge の run ノードは GPU 検証後に記録します。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}