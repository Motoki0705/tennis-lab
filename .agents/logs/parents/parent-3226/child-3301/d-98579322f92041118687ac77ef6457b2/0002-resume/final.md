`clip_037` のDINO・ViTPoseで、実バッチの形状と順序、全39ノードの307配列、sceneの33配列とNPZ本体がバイト一致しました。

厳密比較で差が出た3ノードは、同じ変更前HEADをCPUで2回再生しても変化しました。`body_placement` のソルバ計時がartifact IDを変え、その参照が `scene_assembly` と `event_detection` のexecution keyにも伝わります。GPU比較ではイベントの `code_commit` にも版の差がありました。比較スクリプト内で該当する計時と検証済みの版の来歴を正規化すると、全ノードとscene metadataが一致しました。 [差分とCPU再生の記録](https://github.com/Motoki0705/tennis-lab/issues/3301#issuecomment-7363080399)

| モデル | モデルwall 秒 | GPU待ち 秒 | ピークVRAM MiB | ピークRSS MiB | 初回入力転送から最終デコードまで 秒 |
|---|---:|---:|---:|---:|---:|
| DINO | 224.1 → 174.9 | 67.5 → 73.7 | 1,385 → 1,385 | 1,954 → 2,287 | 155.9 → 101.7 |
| ViTPose | 189.8 → 205.1 | 100.8 → 136.5 | 1,795 → 1,807 | 3,038 → 3,371 | 89.1 → 71.5 |

CLI全体は965.9→1,048.3秒でした。対象外のHMR2に85.5秒、ViTPoseのロードspanに14.5秒の増加がありました。GPU待ちはNVMLサンプルからの推定です。

`codex/parent-3226-issue-3301-primary` のHEAD `fa62a65feffb485363661a06a367086d7e2fd464` を対象に、4カメラの先頭96フレームで前後を交互に各2回測る追試を投入しました。ViTPoseはOMP等を1スレッドにした対照も取り、追加GPU枠は最大25分です。速度の再現確認までPR作成を保留しています。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203739859606895265_2026-12-03T01-09-00-393104734Z_4101367_i3301-clip037-focused-pairs-v1.job"]}}