# 親 #4327 からの補足（Issue にない文脈）

## これまでの実測（先行の子の smoke、いずれも meiji-ia A100 80GB 排他）
- 生成（#4335、LSF 4294）：4問 × N=8 = 32 completion を37.84秒。vLLM の VRAM ピーク 74,371 MiB、KV cache 容量 1,357,531 token。規模が小さく、全体のスループットの代表値ではない。
- token entropy（#4336）：LSF 4295 では 16,384 token に133.05秒（モデル読込12.96秒を含む）だった。修正後の LSF 4296 では 32 completion・31,042 token の計算・直接照合・保存に16.11秒で、PyTorch のピーク割り当ては 11.68 GiB。
- #4018 の RL rollout（32プロンプト × 8 のチャンク同期）は、1ラウンド目（ほぼ打ち切りの長い出力）で約2.7〜3.0k tok/s。未学習 M2 は1ラウンド目の95%、混合 SFT epoch-01 は71%が1024 token で打ち切られた。

## meiji-ia の資源
- 作業ルートは `[local path]`。ログインシェルは tcsh なので bash を明示する。公開記録にはユーザー名を書かず `$USER` とする。
- 混合 SFT のマージ済み重みは `preparation/mixed-3696/merged/epoch-01|02|03`。未学習 M2 は HF キャッシュの固定 snapshot。val 入力は #4335・#4336 の smoke と同じものを使う。
- GPU は LSF 排他（tennis-meiji-ia skill）。投入前に `nvidia-smi` と `bjobs -u all -q gpu` を確認する。合計8時間の上限を超える見込みになったら、親へ返す。

## 人間の方針（2026-12-11）
本評価（4モデル × 固定 val 全件）の実施は、このタスクの見積りを見て人間が決める。所要時間によっては見送るが、実装は main に入れる。
