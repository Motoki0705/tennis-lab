親の判断: `test_cli_query_and_scoped_exports_agree_with_the_persisted_rows` の失敗は、変更前（f94338aaa）でも同じ標準エラーの不一致で再現し、位置の変更の範囲外なので、既存の失敗として受理する。この PR では直さない。

- PR 本文に、既存の失敗であること（変更前でも再現、共通設定の OmegaConf 警告が標準エラーに混ざるのが原因、警告だけを除いた診断では合格）を記録する。
- 既存の DB に `0019_position_support` の適用が要ることも PR 本文に残す。
- ほかに残りがなければ、完了として報告する。
