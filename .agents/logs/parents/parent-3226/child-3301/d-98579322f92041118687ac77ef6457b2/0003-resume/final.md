追試の2組とも短縮しました。4カメラの各先頭96フレームを使い、モデルのウォームアップ後に計測した結果です。

| モデル | 第1組のwall 秒 | 第2組のwall 秒 | 中央値の短縮 |
|---|---:|---:|---:|
| DINO | 51.881 → 31.849 | 50.214 → 31.622 | 37.83% |
| ViTPose | 28.563 → 21.783 | 27.695 → 21.530 | 23.01% |

実バッチの形状・順序と出力配列は全条件で一致しました。ViTPoseは1スレッドの対照でも22.35%短縮しました。全292フレームの比較では、scene配列とNPZ本体がバイト一致し、既存の配置計時に由来する3ノードの生のartifact ID差が残っています。 [#3301の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3301#issuecomment-7363080399)

検証HEADは `fa62a65feffb485363661a06a367086d7e2fd464` です。規約テストは実行中で、通過後にready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T013541Z_29f4ae8b3cba_i3301-prepush"]}}