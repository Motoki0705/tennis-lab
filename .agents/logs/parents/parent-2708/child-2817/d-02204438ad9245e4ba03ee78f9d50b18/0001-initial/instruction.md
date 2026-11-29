# 担当: #2817 knowledge READMEを短い入口にし保存仕様を分割する（親 #2708）

担当issue #2817 の本文（具体的な変更内容・対象範囲・Acceptance checklist）が作業仕様の正本。親 #2708 の「C. READMEを短い入口にし、仕様は1か所ずつに分ける」と「調査結果3」を前提として読むこと。

## 補足指示（親の判断）

- 分割先のファイル名・分け方は #2817 のたたき台から始め、既存文書（`knowledge/webui/README.md`、`.agents/skills/knowledge-control/` のSKILL.md・references、`knowledge/Papers/README.md` など）を確認して重複を作らないよう決める。採用理由をPR本文に書く。
- 旧 `knowledge/README.md` の見出しアンカーへの参照は repo 内を `git grep` で洗い出し、移動先へ更新する。`.agents/logs/` 配下の自動生成ログは対象外（更新しない）。外部（Issue/PR本文）に貼られたURL向けに、主要見出しについては入口READMEに短い転送案内（移動先へのリンク）を残すか、残さないかを決めて理由をPRに明記する。
- `kg_summary.py` のリンク検査に新しい文書を含める。移動した主要見出しへの参照（fragment）を検証する仕組みを足す場合は、既存の検査方針に沿って小さく実装し、pytestを付ける（意味のあるテスト: 存在しないfragmentを検出すること）。
- 兄弟の子Issue（#2818 タグUI、#2815 引用ビュー）が別worktreeで `knowledge/webui/README.md` の機能説明とWeb UIのコードを並行して変更する。本Issueでの `knowledge/webui/README.md` の変更は、変動する件数の固定記載（「現在の200ノード規模」等）の整理と、保存仕様の参照先の更新に限定する。Web UIのコード（`knowledge/webui/src`・`tests`）は触らない。
- 仕様の意味は変えない（移動・要約・リンクのみ）。規約・根拠を削って行数を合わせない。旧README各見出し→移動先の対応表をPR本文に載せる。

## 検証と受け渡し

- `.venv/bin/python .agents/skills/knowledge-control/scripts/kg_validate.py --check-summary`（実際の引数はskillのREADMEで確認）、変更した検査器のpytest、pre-commitを通す。
- PR本文は日本語。`Closes #2817` を書く。PR本文に受入条件ごとの証拠を記す。
- ready PRを作成してpushし、PR番号・完全なHEAD・検証結果を報告して、PR CI完了前に `state: "done"` を返す。
