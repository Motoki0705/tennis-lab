#2782 は指定 branch `codex/parent-2756-issue-2782-primary` に実装し、ステージ済みです。runtime・provenance・orchestration を分離し、単一 clip・video batch・multiview が宣言する終端ノードから `SceneResult` を公開するよう変更しました。

指示の記載は11件でした。基準コミットでローダーが参照する全12件を移動・登録し、wheel 内でもバイト一致を確認しました。Ruff・mypy、旧参照の検査、関連互換テスト14件、履歴 FP32 fixture の再現が通過しています。

指定の回帰スイートと、実データの frozen V4・`projects.json` 読込監査を起動しました。結果確認後に commit・push・ready PR 作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T004257Z_86a60f558a03_phase1-regression","20261129T004257Z_b72ad5239989_phase1-frozen-v4"]}}