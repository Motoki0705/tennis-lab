修正版 `58c997e92` を [PR #4475](https://github.com/Motoki0705/tennis-lab/pull/4475) にpushしました。規約テスト373件、関連テスト40件、ruff・mypyが合格し、長系列DPT・queryとConvNeXt heatmapは、削除前と同じHydra設定でCPU各1更新を確認しました。

初回PR CIの217件の失敗・エラーのうち、215件はmainでも同じテストIDと結果区分で再現しました。PR固有の2件は旧 `hybrid` 参照で、修正後の該当テストは合格しています。照合結果と実測をPR本文に記録しました。 [初回PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48972270673) · [mainの比較CI](https://github.com/Motoki0705/tennis-lab/actions/runs/48975704692)

修正版の全体CIを実行中です。再開後にmainとの最終照合をPRへ追記します。 [修正版のCI](https://github.com/Motoki0705/tennis-lab/actions/runs/48978466146)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T131401Z_36c74f8e2373_issue-4440-final-ci-48978466146"]},"pr":4475,"head":"58c997e925b91398e526d395ece7ab298c07b0a2","verification":[{"status":"passed","summary":"修正版で規約テスト373件、関連テスト40件、ruff、mypyに合格"},{"status":"passed","summary":"Hydra設定3構成の削除前後一致、長系列DPT・queryとConvNeXt heatmapのCPU各1更新を確認"},{"status":"failed","summary":"初回PR CIの217件中215件がmainでも再現。PR固有の旧hybrid参照2件は修正後のローカル検証で合格"}]}