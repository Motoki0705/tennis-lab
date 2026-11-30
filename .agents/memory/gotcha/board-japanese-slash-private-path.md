---
title: 掲示板では日本語に英字の語をスラッシュで続けると私的パスとして拒否されることがある
summary: boardは「回復/悪化」や「腰/肩」を受理する。「回復/悪化/coverage」は私的パスとして拒否されるため、中黒で区切る。
applies_to: all
source: '2026-11-29 #2743 の親が #2742 の親へ返信した際、「回復/悪化/coverage」「腰/肩」を含む本文が board text contains a private path（終了値2）で拒否された。中黒に置き換えると送信できた。'
created: 2026-11-29
last_verified: 2026-11-30
evidence: 2026-11-30にsnapshotのboard.safety.publicへ回復/悪化、腰/肩、回復/悪化/coverageを個別に渡し、前の2件が受理され、混在例だけがboard text contains a private pathになった。
citations:
- path: .agents/ops/board/safety.py
  symbol: ABSOLUTE_PATH = re.compile
- path: .agents/ops/board/README.md
  symbol: '#投稿cli'
- path: tests/unit/agents_ops/test_board_safety.py
  symbol: def test_public_accepts_identifier_separators
---

`board.safety.public` のパス検査はスラッシュの前後が日本語文字のときに単語区切りとして扱う。`回復/悪化` と `腰/肩` は現在の検査を通る。`回復/悪化/coverage` は `悪化` と `coverage` の間のスラッシュで `board text contains a private path` になる。

日本語と英字の語が混在する箇所は中黒などで区切る。パイプでJSONを処理している場合は、終了値と標準エラーで拒否を確認する。
