`player_association` の扱いに親の判断が必要です。本番設定では各クリップで256〜304件のCLIP-ReID特徴をGPUで再計算します。保存済み成果物にはその特徴行列が見つからず、同じ入力でCPU部分を再実行できません。この段をCPU実測の欠測とし、i2363の履歴を参考値として別掲する方針で進めてよいか判断をお願いします。

- 固定7本のGPUカーネル時間は既存記録から **2,759秒**と概算しました。転送は帯域8〜24 GB/sの仮定で19〜57秒です。同期付き `clip_037` との照合では画像4モデルの差が−22.4〜+1.5%で、GVHMRは単体計測2.19 msと記録span 211.58 msに開きがありました。 [モデル別の概算](https://github.com/Motoki0705/tennis-lab/blob/fdbeaa656c56f8bfec99c040417ad77974f3b0f4/knowledge/runs/run-i3228-scene-timing/gpu-estimates.json)
- `clip_027` の16フレームで三角測量をCPU再実行し、主スレッドCPU **3.116秒**、wall **3.217秒**でした。出力5配列はi2363とバイト一致し、関連45テストが通りました。全235フレームの試行は55秒の上限で停止しました。
- CUDA初期化とGPU queue投入は0件です。7本のCPU実測、プロファイル、並列性計測、DAG模擬は未実施です。 [#3228の作業記録](https://github.com/Motoki0705/tennis-lab/issues/3228#issuecomment-7332021177)

計測対象は main `d396f0a9f4d2da158f4450a0c2c4f13fbbf44a5c`。成果物は `codex/parent-3226-issue-3228-primary` のローカルコミット `fdbeaa656c56f8bfec99c040417ad77974f3b0f4` に保存しました。PRは未作成です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}