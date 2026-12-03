修正HEAD `75b28df8ae0318a1fd0c5c1dea5f99a474aee3f7` で、複数クリップのViTPoseの短縮を確認しました。ウォームアップ後に前後を交互に2組測り、両モデルとも両組で短縮しました。 [PR #3325の計測記録](https://github.com/Motoki0705/tennis-lab/pull/3325)

| モデル | 第1組 | 第2組 | 中央値の短縮 |
|---|---:|---:|---:|
| DINO | 26.762 → 15.954秒 | 24.184 → 15.841秒 | 37.59% |
| ViTPose | 13.828 → 11.106秒 | 14.061 → 11.129秒 | 20.27% |

全292フレームの再構成では、実バッチ形状と投入順、全39ノードの307配列、sceneの33配列とNPZ本体が一致しました。既知の計時値と検証済みのコミット来歴を正規化すると、全参照とscene metadataも一致しました。GPU再検証は25分21秒で完了しました。

push前の規約試験を起動しました。成功を確認してから同じready PRへpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T031426Z_30bd1bd3c1a8_i3301-invariant-prepush"]}}