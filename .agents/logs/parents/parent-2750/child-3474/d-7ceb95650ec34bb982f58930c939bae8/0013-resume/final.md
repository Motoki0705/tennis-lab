正式レビューの major 4件を修正し、`codex/parent-2750-issue-3474-primary` の HEAD `bdb30430125598525bae415567c153be049c04f7` を push しました。PR は ready で、対応内容と検証結果を本文に記録しました。[PR #3477](https://github.com/Motoki0705/tennis-lab/pull/3477)

1. **教師と評価の文法** — M4 思考の `<[local path]>` 直後に、固定テンプレートと同じ改行トークン ID `271` を必須にしました。M4 思考と M2〜M4 非思考の教師出力を、固定 tokenizer と実際の XGrammar で終端まで1トークンずつ検証しました。
2. **打ち切りの集計** — 思考終了前の上限到達は `truncated`、終了後の呼び出し欠落や引数破損は `parse_error` に集計します。単体テストで件数と候補別の遷移を確認しました。
3. **M4 の既定設定** — 思考ありは `xhigh`、生成上限65,536、コンテキスト73,728、同時32件、バッチ上限8,192、MTP 無効、seed 0。非思考の tool call は同時8件、バッチ上限16,384です。CLI の既定値と、入力展開後に生成枠を確保できるかの境界をテストしました。
4. **再採点の境界** — 保存した思考・回答を生出力と照合し、境界を裏付けられない記録と矛盾する分割を拒否します。LSF 3501 を含む12条件で保存済みの指標と一致し、7組の候補別比較 JSON もバイト単位で一致しました。

関連 pytest 55件、固定資産の統合テスト9件、pre-commit、push 前の規約テスト286件が通過しました。push 後の CI は起動済みです。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47317534257)

LSF 3529 の64件は修正前の文法で生成したことを knowledge に追記しました。修正後の GPU 動作と val 全件の結果は未確認です。[LSF 3529 の記録](https://github.com/Motoki0705/tennis-lab/blob/bdb30430125598525bae415567c153be049c04f7/knowledge/nodes/event_vlm/000026-run-i3474-m4-thinking-tool-val64.md)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}