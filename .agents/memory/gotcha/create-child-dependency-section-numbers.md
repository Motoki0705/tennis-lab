---
title: create-childは子specの依存関係節にある#番号を先行子として検査する
summary: create-childは子specの「依存関係」節の#番号を先行子とみなす。既存の子でない番号（他親のissueなど）があると拒否されるので、その節には番号を書かない。
applies_to: all
source: '#3226 のC1作成（2026-12-02）。依存関係節に他親のissue番号（#2702・#2707）を書いたら拒否された。番号を外すと #3228 が作成できた'
created: &id001 2026-12-02
last_verified: *id001
evidence: .agents/ops/parent/session.py の create-child で、dependencies キーがないとき、描画した本文の依存関係節から番号を取り出し、既存の子かどうかを照合しているかを確かめる
citations:
- path: .agents/ops/parent/session.py
  symbol: new child dependency is not an existing child
---

`tl parent create-child --spec` で JSON に `dependencies` キーがない場合、CLIは描画した子本文の `## 依存関係` 節から `#番号` を取り出し、すべてがこの親の既存の子であることを要求する。queueで先に並んでいる他の親のissueのように、文脈として番号を書いただけでも `new child dependency is not an existing child` で拒否される。

- 他のissueへの参照は、依存関係節では番号なしで書く。番号は対象外や作業状況など、別の節に置く。
- `"dependencies": []` を明示すると、この検査は通る。ただし、依存関係節は「なし。」に置き換えられ、書いた説明は消える。
