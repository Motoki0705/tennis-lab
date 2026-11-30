`codex/parent-2753-issue-2753-primary` をpushし、`Refs #2753` を維持して検証結果を追記しました。HEADは `56a3d9adb69fbfa3884d50e6372c689834f1a348` です。[PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827)

- CIの2件は、新CLIの実行境界が台帳に未登録だったことが原因です。`inventory.py` にCLIと既存のパス検証を登録し、契約テストと監査の両方が通過しました。
- #2756 Phase 1〜4を含むmainをマージしました。`event_detection` の移動はmainから取り込み、PR側のimportはそのまま有効でした。Alembicのheadは `0003` の1本です。
- 規則v2のtrain/val 58点を両モードで再実行し、全点の判定・保留理由、P0/P1/P2のスコア列と全指標が一致しました。自動イベント・追跡カバレッジ・3D入力のハッシュも全点で一致しました。`input_sha256` の差は、出典に含まれるHEADを揃えて再計算すると解消しました。

構成・analytics・PostgreSQL結合テストは **614件成功、564.85秒、skip 0件**。pre-commitのruffとmypyも通過しました。test splitと終了原因GTは今回の検証対象外です。新HEADのCIは実行中です。[CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46243150073)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}