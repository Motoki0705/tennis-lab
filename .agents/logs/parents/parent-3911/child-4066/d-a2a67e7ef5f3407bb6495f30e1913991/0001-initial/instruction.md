補足（Issueにない事情）:
- ワーカーはWSL上のheadless環境で動くため、Windowsのデスクトップアプリ（LM Studio のGUIなど）を画面操作できない。GUIでしか確かめられない項目は、公式資料・CLI（`lms` など）・SDKで確かめられる範囲を記録し、残りは「未確認（人間の試用で確認）」として試用チェックリストに回す。推測で可とは書かない。
- 実モデルの推論は不要。PoCは要求を記録するスタブで行い、GPUは使わない。Docker などの導入がこのマシンで使えない場合は、その事実と代替（pip・uv 等）を記録する。
- UIの導入物・スタブ・ログは worktree 外の `outputs/event_vlm/serving/ui-survey/`（メインcheckoutの outputs 配下）に置き、repo にはコミットしない。PRは不要（成果は子issueコメント）。
- 期限は 2026-12-11。12/10 中に机上比較表とPoC対象の選定を子issueに一度コメントしてから、PoCへ進む。
- 並行して #4068・#4067（登録簿・重み準備[local path]）が `src/tasks/event_vlm/serving/` を実装している。この子では repo のコードを変更しない。
