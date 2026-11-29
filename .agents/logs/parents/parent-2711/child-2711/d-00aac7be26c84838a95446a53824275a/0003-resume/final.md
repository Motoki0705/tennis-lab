#2711 の実装をpushし、受入条件6項目の証拠を記載したready PRを作成しました。[PR #2851](https://github.com/Motoki0705/tennis-lab/pull/2851)

- ブランチ `codex/parent-2711-issue-2711-primary`
- HEAD `5b3a408f3be288428f51be4e1ab3164633b30538`
- 関連テスト230件、Ruff、mypy、pre-commitが通過しました。独立cloneではCPU smoke 7件、profile省略時のCPU維持、GPUへの明示切替を確認しました。`uv.lock` に差分はありません。
- sceneは第三者資産14点を検証して取り込み、新しいシェルからpreflight 28項目が終了コード0で通過しました。資産不足・不一致と共有先への書き込みは停止し、復旧後は同じCUDA拡張を再利用しました。GPU推論は未実施です。

検証workspaceは保全しています。[開発環境 10.12 GB](https://github.com/Motoki0705/tennis-lab/blob/5b3a408f3be288428f51be4e1ab3164633b30538/outputs/2711-verification/dev-5b3a408f3be2) · [scene 20.14 GB](https://github.com/Motoki0705/tennis-lab/blob/5b3a408f3be288428f51be4e1ab3164633b30538/outputs/2711-verification/scene-5b3a408f3be2)

PR CIはキューに入りました。[CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46226551162)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}