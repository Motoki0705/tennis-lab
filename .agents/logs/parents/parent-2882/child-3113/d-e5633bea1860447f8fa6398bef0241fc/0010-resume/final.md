[PR #3156](https://github.com/Motoki0705/tennis-lab/pull/3156) を ready にしました。ブランチは `codex/parent-2882-issue-3113-primary`、HEAD は `72a0f950539b0a72e19f47c0f42c1a3a203bc5b1` です。関連テスト62件、pre-commit、push 前規約テスト285件が通過しました。規約テストの実行時間は308.09秒です。[実行中の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46749935270)

全69本で HMR2・GVHMR の先行計算結果を再利用し、GT 付きで組み立てました。再実行は `status="verified"` を返し、ボール345配列、イベント620件、47/11/11 split が v5 と一致しました。raw mask と凍結 v4/v5 のチェックサムも照合しました。analytics の標準入口で全69本を読み戻し、GT は確定271行・混合2行・保留3行でした。[組立・再検証記録](https://github.com/Motoki0705/tennis-lab/issues/3113#issuecomment-7326397215)

検証済み成果物は `outputs/meiji-v6-full/release/` にあります。正式公開、公開 manifest への Auto の採用、品質監査は親 #2882 の段階Bです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}