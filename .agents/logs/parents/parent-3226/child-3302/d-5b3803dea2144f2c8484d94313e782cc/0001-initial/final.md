#3302 の `triangulate_points` を解析ヤコビアンに置き換えました。関連試験59件と pre-commit の Ruff・mypy が通りました。追加した微分試験3件は、通常配置、ほぼ平行な視線、投影分母がゼロに近い場合を有限差分と照合しています。

| CPU比較 | 最大座標差 |
|---|---:|
| 人物三角測量 `clip_027` の16フレーム | 0.267 µm |
| ボール再構成 `clip_027` の235フレーム | 0.238 µm |
| BLCS 幾何ベースラインの代表入力 | 0.060 µm |
| ball3d 注釈オラクルの代表入力、全視点と各除外視点 | 0.119 µm |

上記の比較では有効 mask・inlier・棄却理由が完全に一致しました。

固定7本・5,376フレームの再生は、ローカル job `20261203T000919Z_db1ce4b9e00b_i3302-jacobian-replay-v2` で実行中です。初回は DINO サブモジュールの未初期化で停止し、C1 と同じ固定版を初期化して再投入しました。

比較元 HEAD は `04e1efec953e12af5eed14c813a63870e04bc89c` です。全件の同値性、標準・多視点の S1 配置と scene、三角測量の主スレッド CPU 時間と wall の結果を受け取り次第、PR 作成の可否を判断します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T000919Z_db1ce4b9e00b_i3302-jacobian-replay-v2"]}}