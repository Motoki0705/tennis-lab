正式レビューのmajor 4件を修正し、[ready PR #3325](https://github.com/Motoki0705/tennis-lab/pull/3325) にpushしました。ブランチは `codex/parent-3226-issue-3301-primary`、HEADは `75b28df8ae0318a1fd0c5c1dea5f99a474aee3f7` です。 [CI run #5580](https://github.com/Motoki0705/tennis-lab/actions/runs/47027297474) の起動を確認しました。

| 修正 | コミット | 回帰試験 |
|---|---|---|
| 先読み中断時の例外伝播と資源解放 | `51f9016dc925b8b62df45b299d60c578fe81d6e2` | `test_prefetch_preserves_interruption_while_future_is_running` |
| 個別カメラのDINOのバッチ境界 | `68ba0fc776f0b946b504ec7b78ce4780c222dfdd` | `test_camera_dino_splits_resize_shapes_within_fixed_frame_windows` |
| ViTPoseで先行投入を維持し、失敗クリップの行を破棄 | `75b28df8ae0318a1fd0c5c1dea5f99a474aee3f7` | `test_clip_write_failure_preserves_surviving_batches_and_publication` |
| 全フレーム指定のViTPoseをバッチ単位で前処理 | `84cdaee4ecf0410a50596f49f38293487393b9ce` | `test_dense_crop_batches_decode_lazily_and_match_legacy_preprocessing` |

複数クリップの追試では、ウォームアップ後のwall中央値がDINOで **37.59%**、ViTPoseで **20.27%** 短縮しました。

| モデル | 第1組 | 第2組 |
|---|---:|---:|
| DINO | 26.762 → 15.954秒 | 24.184 → 15.841秒 |
| ViTPose | 13.828 → 11.106秒 | 14.061 → 11.129秒 |

`clip_037` の全292フレームで実バッチ形状と投入順、39ノードの307配列、sceneの33配列とNPZ本体が一致しました。生のartifact IDは36ノードで一致し、既知の計時値と検証済みのコミット来歴を比較時に正規化すると、全参照とscene metadataも一致しました。

単体119件、統合60件、push前の規約試験286件、pre-commitのRuff・mypyが通過しました。新HEADのCI結果と、#3304での固定7本の統合E2Eが残っています。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}