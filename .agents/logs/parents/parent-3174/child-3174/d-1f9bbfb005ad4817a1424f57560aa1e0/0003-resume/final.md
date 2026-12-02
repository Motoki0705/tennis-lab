#3174 の修正をpushし、ready PRを作成しました。期限削除で保存済みの `id` と `admin_identity` を維持し、不正なstateは書き込み前に `CleanupError` で拒否します。 [PR #3184](https://github.com/Motoki0705/tennis-lab/pull/3184)

- ブランチ `codex/parent-3174-issue-3174-primary`
- HEAD `a28e5053ef75764c2aecc7f0c60e2d0cf01bbfd2`
- 回帰テストは新規2件、既存1件を拡張。修正前は削除後の再スキャン失敗などを再現し、修正後は3件成功（2.16秒）。
- 指定E2Eは280件成功（70.68秒）。pre-commitのRuff・mypyも通過。
- push前の規約テストは116件成功（pytest 61.54秒、規約テスト全体64.69秒）。

CIの起動を確認しました。完了確認は親のレビュー進行CLIに引き継ぎます。実機stateの6件の修復と日次実行の確認はmerge後に親が担当します。 [CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46695838827)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}