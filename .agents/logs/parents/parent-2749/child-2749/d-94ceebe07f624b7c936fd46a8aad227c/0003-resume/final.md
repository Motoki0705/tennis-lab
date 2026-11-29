重複区間の観測を再割当する **T2を本番の既定経路に採用**し、[PR #2846](https://github.com/Motoki0705/tennis-lab/pull/2846) をレビュー可能な状態で作成しました。ブランチは `codex/parent-2749-issue-2749-primary`、PR HEADは `ebac09bae930a0b9997771b327b09ad608b8ec95` です。CIとKnowledge libraryのチェックがキューに入りました。

### 固定入力と独立評価

固定 `multiview-v5` の69本で、現行T0の追跡配列と選手選別を再現しました。4枠すべてに実測があるのは **43,726/46,228時刻** でした。未達の2,502時刻を4視点の独立注釈と照合した結果は、時間分断 **2,031**、有効候補不足 **211**、選別除外 **88**、同一トラック内の別人混入 **59**、同一人物の2枠採用 **0**、判定不能 **113** でした。 [clip別・時刻別の根拠](https://github.com/Motoki0705/tennis-lab/blob/ebac09bae930a0b9997771b327b09ad608b8ec95/knowledge/runs/run-i2749-multiview-tracking-ablation/missing_causes.json)

4視点の元映像と2D関節から、33本の2,296区間・6,462 cropを目視し、確認した区間の元検出行を3D候補の支持行へ対応させました。devは `007, 013, 018, 029`、凍結testは `044, 049, 056, 061` で、4台とも元動画フレームの重複は **0**。`014` は診断専用です。testの33時刻では4人全員の2D存在を確認できなかったため、全2,986時刻での下限と、4人の存在を確認した2,953時刻での集計を併記しました。 [独立GTと評価条件](https://github.com/Motoki0705/tennis-lab/blob/ebac09bae930a0b9997771b327b09ad608b8ec95/knowledge/runs/run-i2749-multiview-tracking-ablation/README.md)

| 条件 | dev 正しい4人の実測 [local path],246 | 凍結test 正しい4人の実測 [local path],986 | test IDF1 | test HOTA |
|---|---:|---:|---:|---:|
| T0 現行 | 1,457 | 2,187 | 0.95430 | 0.92146 |
| T1 外観 | 1,457 | 2,187 | 0.95430 | 0.92146 |
| T2 再割当 | 1,919 | 2,676 | 0.97556 | 0.95445 |
| T3 外観＋再割当 | 1,919 | 2,676 | 0.97556 | 0.95445 |

同一グラフのT2とT3で外観コストによる割当変更はありませんでした。devで確認できた残差と外観の結果を踏まえ、S・C・Pは見送りました。設定を凍結してtestを1回評価し、T2から再割当を外すleave-one-outはT0に一致しました。T2で**正しい4人が揃う時刻は489増加**し、T0で正解だった時刻の損失は0でした。保留率は4.722%→0.586%、誤人物・混入率は0.149%→0.160%で、新たに採用した上流の混入候補2件は正解から除きました。 [全指標とclip別差分](https://github.com/Motoki0705/tennis-lab/blob/ebac09bae930a0b9997771b327b09ad608b8ec95/knowledge/runs/run-i2749-multiview-tracking-ablation/factorial.csv)

### 本番経路と現行GVHMR

`multiview_tracking` の `tracking.py`、`reassignment.py`、`reprojection_inputs.py`、`slot_assignment.py`、`storage.py` などに、固定core、部分断片の再割当、元検出行と重複人物の排他、終了状態の記録を統合しました。`PoseTracks` v1の全候補保持と実測・補間mask、重複1人、近接する別2人、core矛盾、外観欠測、タイムアウトをテストしました。公開CLIでも代表3本の全 `PoseTracks` 配列が実験T2と一致しました。 [本番の入出力契約](https://github.com/Motoki0705/tennis-lab/blob/ebac09bae930a0b9997771b327b09ad608b8ec95/src/tennis_scene/multiview_tracking/README.md)

| clip | GVHMRが4人揃う時刻 | 配置済みメッシュが4人揃う時刻 | 根位置の隣接移動距離 P95 |
|---|---:|---:|---:|
| `013` | 98→234 [local path] | 195→453 [local path] | 0.03016→0.03022 m |
| `014` | 127→231 [local path] | 253→460 [local path] | 0.05035→0.05167 m |
| `029` | 365→496 [local path] | 726→988 [local path] | 0.05872→0.05797 m |

両条件の身体推論は6つの新規ストアで実行しました。`clip_014` はf254の元ID 0を保持し、元ID 30のf255以降を同じ枠へ接続しました。4視点で照合した7時刻では正しい4人の実測が3→7時刻でした。`013`・`029` の共有GPUジョブは、書き出し後に実行中のシェル更新が干渉して終了コード2を返しました。別プロセスで全6条件の推論完了、保存配列、入力digestを検証しました。 [再計算・棄却内訳](https://github.com/Motoki0705/tennis-lab/blob/ebac09bae930a0b9997771b327b09ad608b8ec95/knowledge/runs/run-i2749-multiview-tracking-ablation/body_comparison.json)

### ローカル検証と成果物

| 検証 | 終了コード | 結果 |
|---|---:|---|
| `pytest` のtennis_scene unit・integration・e2e | 0 | 2,133成功、20スキップ、843.53秒。関連20件も個別に通過 |
| `ruff`、`mypy --follow-imports=skip`、`pre-commit` | 各0 | mypyは変更関連28ファイル |
| `kg_validate.py --check-summary` | 0 | 796ノード、エラー・警告0、summary 19,940文字 |
| `kg_repro_paths.py` | 0 | 490本・632参照、欠損・検証不能0 |

初回の統合テストで発生した依存不足と実行環境の制限は、作業出力内の固定依存、ファイル記述子上限、並列度を調整して解消しました。再現手順・集計・図は [knowledge/runs/run-i2749-multiview-tracking-ablation](https://github.com/Motoki0705/tennis-lab/tree/ebac09bae930a0b9997771b327b09ad608b8ec95/knowledge/runs/run-i2749-multiview-tracking-ablation)、#2742・#2746への受け渡しは [knowledge node 000111](https://github.com/Motoki0705/tennis-lab/blob/ebac09bae930a0b9997771b327b09ad608b8ec95/knowledge/nodes/tennis_scene/000111-run-i2749-multiview-tracking-ablation.md) に記録しました。評価範囲はMeijiの1撮影セッションで、#2742との組合せは身体側の方式確定後です。

| `outputs/i2749_multiview_tracking/` 内の成果物 | SHA-256 |
|---|---|
| `test/test.json` | `adb3a56deda7208b4d9f7c50896e2df23f5da527e65a5ea8cde7aa198905a702` |
| `dev/comparison/clip_013/clip_013_T0_T2.mp4` | `d0570e0fc3920f75687e46979ad465427cf631312da01567679a8dd297dcac59` |
| `diagnostic/comparison/clip_014_T0_T2.mp4` | `83cf684d5a4bd5f218d1c72ac5bfe2bfb6793c47630ad8e1b1e845b1af622c3b` |
| `dev/comparison/clip_029/clip_029_T0_T2.mp4` | `9df878ab0d34703c9079a4c80bf5d6943f917e669fb75875b7c074d788f1f80a` |

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}