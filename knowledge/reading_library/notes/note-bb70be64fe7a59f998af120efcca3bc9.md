---
id: note-bb70be64fe7a59f998af120efcca3bc9
type: note
recorded_at: '2026-12-12T03:00:02Z'
papers:
- paper-2025-beyond-pass-k
schema_version: 1
author: user
edited_by_ai: true
---

Pass@64 は RL の最終的な到達点の予測に適している。しかし、問題そのものをランダムに推論しても解ける確率が一定以上高い場合には、それが有効にならないことがあると学んだ。Pass@64 にはランダムサンプリングによる単なる統計的な優位性が含まれるため、Cover@τ という別の指標を使う必要がある。

これは自分が取り組んでいる event VLM でも有効だと感じた。
