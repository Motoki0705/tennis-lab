補助担当3人がすべて完了しました。4軸を統合して記録専用PRを作ってください。

## 補助担当の成果（各branchの完全HEAD）

- 軸B: branch `codex/parent-2750-issue-3138-axis-b`、commit `ca297ebd473082cf98f3cdadddfcf3d30017ea0c`（`knowledge/reports/tennis-cpt-web-corpus-review.md`、`...-proposals.md`、文献ノード9件）
- 軸C: branch `codex/parent-2750-issue-3138-axis-c`、commit `baf974589cb305dd5c5a8ea405da277752de3c0d`（`knowledge/reports/tennis-vlm-corpus-axis-c.md`、`...-proposals.md`、文献ノード6件）
- 軸D: branch `codex/parent-2750-issue-3138-axis-d`、commit `4471540132c1a666423a02ba329182b8d04f0605`（`knowledge/reports/tennis-vlm-sports-video-review.md`、`tennis-vlm-source-survey.md`、`tennis-vlm-corpus-proposals.md`、文献ノード7件）

## 親の判断

親は4軸の採否案を照合し、判断記録を #3138 にコメントした: https://github.com/Motoki0705/tennis-lab/issues/3138#issuecomment-7316424103 。`gh issue view 3138 --comments` で読める。

## やること

1. 3つのbranchを自分のbranchへ取り込む（merge commit可）。履歴を書き換えない。
2. 配置を揃える: 4軸の報告書を `knowledge/reports/tennis-vlm-cpt/` の下へ移し、ファイル名を軸ごとに揃える（例 `axis-b-web-corpus-review.md`）。移動に合わせて相互リンクを直す。
3. 同じ文献が複数の軸で別ノードとして登録されていないか確認し、重複があれば1つにまとめる。トピックの登録先も揃える。
4. 索引 `knowledge/reports/tennis-vlm-cpt/README.md` を作る（既存があれば更新）。4軸の要約、テキストのみのCPTがVLMへ与える影響（効果・悪影響・対策）をまとめた節、各軸の提案一覧へのリンク、親の判断記録へのリンクを置く。親の判断の内容はコメントが正本なので、索引には転記しない（二重管理しない）。
5. 4軸の主張が食い違う箇所があれば、索引に「食い違い」として並べ、どちらの出典かを示す。
6. knowledge検証（kg_validateなど既存の検査）、関連pytest、pre-commit、共通指示の規約テストを通す。
7. 記録専用PRを作る。本文は日本語、`Closes #3138`、`## 実行証拠` の節にはJSONのコードブロック1つだけ（実行を伴わない受入なので `{"head_sha":"<完全SHA>","status":"not_required"}`）。補足は別の見出しに書く。
8. ready PRの番号・完全なHEAD・検証結果を報告し、PR CI完了前に `state: "done"` を返す。

4軸の結論を変える必要があると判断した点（親の判断と矛盾する新しい根拠など）があれば、PRを作らずに `needs_parent` で返してください。
