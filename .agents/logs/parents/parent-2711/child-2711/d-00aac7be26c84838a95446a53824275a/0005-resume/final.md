レビュー指摘6件を修正し、同じブランチ `codex/parent-2711-issue-2711-primary` にpushしました。PR本文の実行証拠も新HEAD `27d6637482d43a95adbfda2588d600b39fd58e98` に更新しました。[PR #2851](https://github.com/Motoki0705/tennis-lab/pull/2851)

- **M1・M2** 実worktreeで `outputs` を含む共有先を表示して停止しました。DINOに変更がある場合と別commitの場合も停止し、setup実行前のファイルとHEADを保持しました。
- **M3・M4** GPU検出とlockfile整合確認を追加しました。GPUを非表示にした場合、非互換のアーキテクチャ `8.6` を指定した場合、依存定義とlockfileが不整合の場合に終了コード1を確認しました。`doctor` 前後で検証対象のファイルに変化はありませんでした。
- **P1・P2** profileの振り分けを `src/tennis_scene` に移し、NHT不足の警告と `--strict` の動作を確認しました。

関連pytest 249件、独立CPU cloneのsmoke 15件、pre-commitが通過しました。独立scene cloneでは新しいシェルからpreflight 28項目がすべて成功しました。GPU推論は未実施です。新旧の検証workspaceは保全しています。

新HEADのPR CIは実行中です。[CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46230953393)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}