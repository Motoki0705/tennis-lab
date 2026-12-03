**採用判断が必要です。** major 4件の修正後も `clip_037` の実バッチと全配列は一致しました。複数クリップの追試ではDINOが36.27%短縮し、ViTPoseは2組とも遅くなり、中央値で5.46%増加しました。両モデルのwall合計は21.43%短縮しました。 [PR #3325](https://github.com/Motoki0705/tennis-lab/pull/3325)

| モデル | ウォームアップ後 第1組 | 第2組 | 全292フレームの単一クリップ |
|---|---:|---:|---:|
| DINO | 24.870 → 16.082秒 | 25.305 → 15.893秒 | 224.1 → 158.3秒 |
| ViTPose | 14.018 → 14.796秒 | 13.682 → 14.416秒 | 189.8 → 131.6秒 |

単一クリップの基準値は保存済みの別時刻の実行です。複数クリップでは、失敗したクリップを除外してから次の実バッチを組むため、ViTPoseのheatmap完了イベント待ちが中央値で8.98秒残りました。

全292フレームで実バッチ形状と投入順、39ノードの307配列、sceneの33配列とNPZ本体が一致しました。生のartifact IDは36ノードで一致し、既知の計時値と検証済みのコミット来歴を比較時に正規化すると、全参照とscene metadataも一致しました。GPU再検証は25分35秒で完了しました。 [#3301の実行記録](https://github.com/Motoki0705/tennis-lab/issues/3301#issuecomment-7363080399)

| 修正コミット | 回帰試験 |
|---|---|
| `51f9016dc925b8b62df45b299d60c578fe81d6e2` | `test_prefetch_preserves_interruption_while_future_is_running` |
| `68ba0fc776f0b946b504ec7b78ce4780c222dfdd` | `test_camera_dino_splits_resize_shapes_within_fixed_frame_windows` |
| `7d1343a2dc9e3b74179f67f08bdb28784f07de74` | `test_clip_write_failure_preserves_surviving_batches_and_publication` |
| `84cdaee4ecf0410a50596f49f38293487393b9ce` | `test_dense_crop_batches_decode_lazily_and_match_legacy_preprocessing` |

関連単体119件、統合60件、Ruff・mypyが成功しました。修正は `codex/parent-3226-issue-3301-primary` にあり、PRの公開HEADは `fa62a65feffb485363661a06a367086d7e2fd464` です。push前の規約試験とpushは保留しています。両モデル合計の短縮で採用するか、複数クリップでもViTPose単独の短縮を求めて再設計するか、判断をお願いします。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}