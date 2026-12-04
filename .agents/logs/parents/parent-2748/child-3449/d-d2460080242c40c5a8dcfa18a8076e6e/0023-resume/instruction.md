# #3449（C23）記録 PR #3462：main の取り込みと knowledge のノード番号の振り直し

実装 PR #3461 は main にマージされました（`51cbe0a4711cd3a4c73fd4b671fcbfcbb9220c5c`）。記録 PR #3462 の base は、親が main に付け替えました。

## 何が起きたか
付け替えの後、Knowledge library の CI（job 144751824416）が、61件のエラーで失敗しました。
- **main にある他の記録を「消した」と判定**：記録ブランチは古い main を元にしています。そのため、後から main に入った `knowledge/runs/run-i3304-fixed-seven-e2e/` と `knowledge/runs/run-i3391-match-sequence-robustness/` を、削除記録のない削除とみなしています。
- **ノード番号の衝突**：`run-i3449-sequence-error-propagation: new sequence must exceed base allocation 196 for tennis_scene`。main ではすでに `000196-run-i3304-fixed-seven-e2e.md` が196を使っています。

## してほしいこと
1. `codex/parent-2748-issue-3449-record` に、最新の `origin/main` をマージしてください（rebase や force push はしないでください）。
2. C23 のノード `knowledge/nodes/tennis_scene/000196-run-i3449-sequence-error-propagation.md` を、main の割り当ての次の番号（197）に振り直してください。`.sequence` も合わせて直してください。ほかのノードの番号や内容は変えないでください。
3. 振り直しに伴って変わるリンク・参照があれば直してください。
4. 記録の内容（`results.md`、`freeze.json`、test の結果、`review-audit/` の出力、README の各節）は変えないでください。マージの結果、内容に差が出た場合は、止めて `needs_parent` で返してください。
5. knowledge の検査をローカルで通してから push してください。共有の `.venv` で `uv sync` は実行しないでください。
6. push 後の GitHub CI（Knowledge library）の結果を確認してください。

## 報告
- 新しい完全な HEAD、マージした main の SHA、振り直した番号
- ローカルで通した検査とその件数
- `git diff <main の SHA>...HEAD --stat` で、差分が C23 の記録だけ（`knowledge/` の中だけ）であること
