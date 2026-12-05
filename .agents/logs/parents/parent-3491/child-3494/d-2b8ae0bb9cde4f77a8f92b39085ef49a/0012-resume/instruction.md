# #3494 再開：WSL の再起動で止まった続き

WSL が再起動し、前回の実行が途中で止まりました。親が確認した現状は次のとおりです。

- worktree は clean。HEAD `12d0555a8d5ba5331f6a9d0330149078a5346954` は origin と一致している。
- 押す前の規約テスト（job `20261204T182313Z_bc788103b2a5_issue3494-prepush-final`）は297件成功。PR の CI もすべて成功。
- PR #3502 はまだ draft で、報告も未完了。

## 1. 参照 v2 の生成コードの置き場所を直す

`knowledge/research/` には Markdown しか置けません（`kg_validate`）。そのため、今は `build_reference.py.md` などのように、コードを `.md` に包んで置いています。これでは、コードをそのまま実行できません。

- C1（`knowledge/runs/run-i2753-terminal-cause-gt/`）と同じ形で、run ノード `knowledge/runs/run-i3494-terminal-cause-gt-v2/` を作ってください。
- 移すもの：`build_reference.py`・`make_review_v2.py`・`review_v2.html`・`review_targets.json` を元の形式で置き、README を添えます。
  - 移したファイルの SHA-256 が、親の指定値（`make_review_v2.py` d81cc25b…、`review_v2.html` 96a1ad2d…、`review_targets.json` cc0dd4ea…）と一致することを確かめてください。
- run ノードの規約（knowledge-control skill、`kg_validate`・`kg_repro_paths`）に従ってください。
- 研究記録の `reference-v2/` は消してください。`baseline.md` からのリンクは run ノードへ向け直します。
- 生成スクリプトを run ノードから実行し、同じ v2（SHA-256 `897388b6…`）が再生成されることを確かめてください。

## 2. 終わり方

- 関連テスト・pre-commit・push 前の規約テストを通して push してください。
- PR #3502 の本文を、第2段階の結果で更新してください。
  - Acceptance checklist の各項目について、証拠を書きます。
  - 書くもの：v1 から変えた点の一覧、clip_028・clip_006・clip_041 への親の判断と理由、v2 と v1 の SHA-256、両モードの baseline、2回の測定の SHA-256 の一致。
- PR を ready にしてください。
- 完全な HEAD と検証結果を報告し、`state: "done"` で返してください。CI の完了は待たなくてかまいません。

長い実行は、これまでどおり `tl parent-local-jobs start` で独立ジョブにしてください。
