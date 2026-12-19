修正版 `921084352` を [PR #4804](https://github.com/Motoki0705/tennis-lab/pull/4804) に反映しました。[Tennis Web CI](https://github.com/Motoki0705/tennis-lab/actions/runs/50517402180) の再実行結果を待っています。

- デモ試験は PC・スマホともに合格
- browser-auth は両モード各14件合格
- 全3,412セルの照合、Python 166件、フロント189件、push前検査289件に合格
- 専用DBの削除を確認済み

全体 CI の失敗179件・エラー29件は、同時期の main とすべて一致しました。担当外の既存不具合として、比較結果をPRに記載しました。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261219T173046Z_b7bc62b8c618_tl4781-web-ci-r2"]},"pr":4804,"head":"9210843525c0f2c35d69559db867bbbdbe29e5bc","verification":[{"status":"passed","summary":"修正版でデモPC・スマホ2件、browser-auth両モード各14件、全3412セルの照合、Python 166件、フロント189件、prepush 289件合格。専用DB削除済み"},{"status":"failed","summary":"初回の全体CIは失敗179件・エラー29件。同時期のmainとの12ジョブ比較で失敗・エラーのテスト名が全件一致。修正版はフロント2ファイルのみで全体CIは未再実行"},{"status":"not_run","summary":"修正版のTennis Web CIは手動起動済み。結果待ち"}]}