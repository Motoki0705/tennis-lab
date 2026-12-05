---
title: Tennis Webのフロントエンド実装はOpusの担当に任せる
summary: Tennis Web（src/tennis_web）のフロントエンド実装を委任するときは、Sol（Codex）ではなくOpusを共通ランナーで起動する。
applies_to: all
source: '2026-12-05、親 #3538 の会話で人間本人が「フロントエンドの部分についてはワーカーをopusにしてください」と指示した。'
created: &id001 2026-12-05
last_verified: *id001
evidence: '人間本人の直接の指示（会話）。適用時は、親issue #3538 の合意コメントに記録した人間の判断と照合する。'
citations:
- path: .agents/ops/lib/README.md
  note: 共通ランナーの --agent claude と write モード
- path: AGENTS.md
  note: ワーカーの既定（Sol）
---

Tennis Web（`src/tennis_web/`）のフロントエンド（ホームページ、アプリ画面、可視化、3D表示）の実装を担当に任せるときは、Opusを使う。backend・DB・統計基盤（`src/tennis_scene/analytics`）の実装は、通常どおりSolの担当で進める。

- 親の `run-worker` は、新規担当のモデルにCodexのモデルしか選べない。Opusの担当は、共通ランナー [agent_exec.sh](../../ops/lib/agent_exec.sh) を `--agent claude --mode write` で、専用のworktreeを指定して起動する。
- 正式レビューは、規則どおり固定のreviewerで行う。担当がOpusでも、reviewerは変えない。
- 一般のSol既定（AGENTS.md）より、この人間の指定を優先する。対象はTennis Webのフロントエンドに限る。
