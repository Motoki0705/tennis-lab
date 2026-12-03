Co-DINO 2モデルのPT16 smokeが各4枚で成功しました。出力はすべて有限で、BBoxは元画像の範囲内でした。

| モデル | ウォーム時の中央値 | NVML最大サンプル | 6,844枚の推論見積もり | 速度試験の見積もり |
|---|---:|---:|---:|---:|
| Swin-L | 629 ms/枚 | 4.95 GiB | 約72分 | 約3.6分 |
| ViT-L | 1,366 ms/枚 | 10.44 GiB | 約156分 | 約7.9分 |

見積もりは各3枚のウォーム時実測から算出しました。全件精度の所要には動画デコード・採点・保存が加わります。

Swin-LのCPU出力は公式 `simple_test` と完全一致しました。同じ1枚のCPU FP32とCUDA PT16を比較すると、全スコアでは共通parity基準を満たさず、固定スコア0.50以上では9件すべてが一致しました。Swin-LのB=1 ONNX exportは200.71秒で完了し、約470.8 MBの成果物を検証しました。TensorRTのビルドとparityは未計測です。[計測記録と再現コマンド](https://github.com/Motoki0705/tennis-lab/blob/12e97bac7fcca8c3913482ab1ecb89571d16fea3/knowledge/runs/run-meiji-codetr-dinov3-detection/CODINO.md)

記録を `codex/parent-2702-issue-2702-primary` の `12e97bac7fcca8c3913482ab1ecb89571d16fea3` にコミットしました。実装HEADの規約テストは121件成功、107.92秒でした。ViT-LのCPU照合とONNX exportを回収し、最終HEADの規約テストを通してからready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T170947Z_8db956cae2e2_codino-vit-l-cpu-smoke","20261201T171229Z_3c845412f7b9_codino-vit-l-onnx-b1"]}}