---
title: 掲示板の本文で日本語の語をスラッシュで区切ると私的パスとして拒否される
summary: 掲示板の投稿で「回復/悪化」のように日本語の語をスラッシュで区切ると private path として拒否され、投稿されない。中黒などで区切る。
applies_to: all
source: '2026-11-29 #2743 の親が #2742 の親へ返信した際、「回復/悪化/coverage」「腰/肩」を含む本文が board text contains a private path（終了値2）で拒否された。中黒に置き換えると送信できた。'
created: &id001 2026-11-29
last_verified: *id001
evidence: 日本語の語をスラッシュで区切った1行の本文で board reply を実行し、拒否されるかを確かめる（実際の投稿を作らないよう、宛先の無い検査用の呼出しやsafety.publicの単体呼出しで試す）。
citations:
- path: .agents/ops/board/safety.py
  symbol: board text contains a private path
---

掲示板CLIの公開検査は、ASCIIのコード識別子どうしの間のスラッシュだけを文中の区切りとして許す。日本語の語をスラッシュでつなぐと絶対パスに見え、`board text contains a private path` で拒否される（投稿は作られない）。

- 区切りには中黒（・）や読点を使う。
- 拒否された後は、スレッドを読んで未投稿であることを確かめてから送り直す。出力をJSONとしてパイプで処理していると、拒否の標準エラーを見落としやすい。
