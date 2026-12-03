# 親から: #3321 がマージされた。実データ比較からPR作成まで進める

PR #3346（#3321、CLIP-ReIDの正規化をバッチ不変にする）がmainにマージされた（merge commit `f23d09b10b1bfe0b512538876493619b0178dfea`）。これで、本番の全モデルの出力がバッチの組に依存しない。

## やること

1. `origin/main` をこのブランチにmergeする（rebaseはしない）。#3346 は `src/tasks/player_association/appearance/encoders.py` と、CLIP-ReIDの利用先のキャッシュ・再開の識別（`CLIP_REID_NORMALIZATION_VERSION`）を変えている。競合があれば両方の意図を保って解き、関連試験を通す。
2. 前回決めたとおり、`clip_027`・`clip_037` の実データで、CPU nodeのワーカー数1と4を比べる（共有queueに `--resource all`・`--issue 3300` で投入、GPUは合計30分以内を目安。超えそうなら投入前に返す）。
   - 空のstoreから、それぞれ同じ入力・同じ設定で実行する。
   - 公開成果物（artifact ID・execution key・全配列・scene NPZ・エクスポート）がバイト一致すること。`body_placement` の計時値（`solver.work.wall_seconds`・`solver.attempts[].final_solve.wall_seconds`）だけは正規化してから識別値を比べ、正規化したフィールドを記録する。それ以外の差は正規化せずに報告する。
   - 自由なバッチの組で、ワーカー数1と4で実バッチの組が変わった場合も、出力が一致することを示す（組が変わった件数を記録する）。
   - wall、ピークRSS、ピークVRAM、GPUの使用率（求められる範囲で）を記録する。
3. 関連試験・push前の規約試験・Ruff・mypyを通して push し、ready PRを作る（PR本文は日本語、`Closes #3300`）。本文に、設計（CPU nodeのプロセス実行と、自由なGPUバッチの組の根拠）、固定7本の投入データの確認、2本の実データ比較、計測、制限を書く。
4. 終わったら `done` で返す。

バイト一致しない差が出た場合は、push せずに、差の場所と原因の切り分けを添えて `needs_parent` で返す。
