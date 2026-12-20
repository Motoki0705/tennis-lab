打球 778 の細目が対象外の失点率 15 セルにも反映される問題を修正し、`68a291e6b` にコミットしました。修正版は対象 pytest 101 件、pre-commit、変更ファイルの型検査に合格しました。

初回検証では両モードで 3,412 セル、うち位置 108 セルが API と一致しました。専用 DB も削除済みです。

修正版の全セル比較・実データ照合・拡大回帰・push 前の規約テストを再投入しました。結果確認後に push と PR 作成へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261220T062739Z_95d5ae96d8cb_tl4839-accept-68a291e6b","20261220T062739Z_0fb2e8a609fe_tl4839-tests-68a291e6b"]},"pr":null,"head":"68a291e6bbfeceabd80528a142b915f0a8764960","verification":[{"status":"passed","summary":"修正版で対象pytest 101件合格、7.11秒。対象外の失点率への波及を防ぐ回帰試験を追加"},{"status":"passed","summary":"pre-commitのruff・mypyと変更Python 14ファイルの型検査に合格"},{"status":"not_run","summary":"修正版の全セル比較、verify_match、DB削除確認、拡大回帰、規約テストは独立ジョブの結果待ち"}]}