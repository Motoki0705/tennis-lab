[PR #4845](https://github.com/Motoki0705/tennis-lab/pull/4845) を ready で作成しました。変更した全 117 セルの一覧と、見直しが必要な 8 点の根拠表を掲載しています。

- 最善推定の保留は **552 → 474 セル**。変更禁止の 374 セルは維持しました。
- strict 全 3,412 セルは生成 ID を除いて一致し、人の確認値も維持しました。
- API 照合は両モード各 3,412 件、うち位置 108 件が一致しました。
- 回帰 1,162 件、規約テスト 210 件、フロント 192 件、ruff・mypy に合格しました。専用 DB は削除済みです。

GitHub Actions の完了結果を待っています。基準 main に既存の失敗があるため、今回の結果との差を確認して PR に追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261220T064155Z_8d66ad225636_tl4839-ci-68a291e6b"]},"pr":4845,"head":"68a291e6bbfeceabd80528a142b915f0a8764960","verification":[{"status":"passed","summary":"最善推定552→474保留、変更117セル、保護対象374セル維持"},{"status":"passed","summary":"strict全3412セルの内容と人の確認値が一致。verify_match両モード各3412セル、位置108セル一致。専用DB削除確認済み"},{"status":"passed","summary":"回帰1162件、prepush 210件（254.24秒）、フロント192件、ruff・mypy合格"},{"status":"not_run","summary":"GitHub Actions全体CI・Tennis Webの完了結果と基準版の比較は独立ジョブの結果待ち"}]}