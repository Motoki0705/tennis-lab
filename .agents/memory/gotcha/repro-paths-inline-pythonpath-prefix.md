---
title: 再現スクリプトの行頭に PYTHONPATH=... を付けると、knowledge のパス検査が未追跡のパスとして拒否する
summary: kg_repro_paths は行頭の PYTHONPATH="$PWD..." \ をrepo rootと解釈せずERRORにする。export PYTHONPATH=... の独立した行にする。
applies_to: all
source: '2026-11-30 #2748 の C4 記録PR #2978 の Knowledge CI と、親による同形の最小例での再現'
created: &id001 2026-11-30
last_verified: *id001
evidence: KNOWLEDGE_DIR に2つの run を置き、行頭に PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \ を付けた repro.sh と、同じ値を export する repro.sh を kg_repro_paths.py で検査する。前者だけが pythonpath "$PWD" の ERROR になる。
citations:
- path: .agents/skills/knowledge-control/scripts/kg_repro_paths.py
  symbol: ROOT_VARIABLES
- path: .agents/skills/knowledge-control/scripts/kg_repro_paths.py
  symbol: BUNDLE_VARIABLES
---

`kg_repro_paths.py` は、`PYTHONPATH` の項目もスクリプトの参照として照合する。2026-11-30、コマンドの行頭に `PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \` を付けると、`$PWD` がrepo rootとして扱われず、`not tracked at HEAD` のERRORになった。同じ値を `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"` の独立した行で設定すると通った。継承した `PYTHONPATH` を落とさないよう、`${PYTHONPATH:+:...}` の連結は残す。

別の記録runのスクリプトを使う場合は、`$SCRIPT_DIR/../<run>/x.py` か `knowledge/runs/<run>/x.py` で参照する。#2978では `git show <sha>:path > $out/x.py` の取り出しが拒否された。参照の形を直したら、importの検索だけで済ませず、スクリプトを最後まで実行して確かめる。#2978では、関数の中の `from compare import` を見落とし、正式レビューのmajorになった。
