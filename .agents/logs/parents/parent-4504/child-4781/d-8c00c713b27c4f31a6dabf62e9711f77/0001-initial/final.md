`2e5da2b89` に実装をコミットしました。推定規則・理由・出所の内訳、矛盾の区別、位置集計の照合を追加しています。集計規則は変更していません。

フロント単体189件、型チェック、pre-commit は合格しました。

**現在は独立ジョブ2件の結果待ちです。** 専用DBでの全セル照合、両モードのbrowser-auth、Python結合試験とpush前検査を実行中です。動画再生試験には人物の映らない合成動画を使用します。

再開後に結果を確認し、必要な修正、専用DBの削除確認、push、ready PR作成、CI確認まで進めます。失敗時に診断用として残した `tl4781-evidence-r1` は同じワーカーが再検証後に回収します。本番には触れていません。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261219T162059Z_c82439e46947_tl4781-prepush","20261219T162059Z_2ee23273d403_tl4781-reviewed"]},"pr":null,"head":"2e5da2b892e1f8bd50c8dfece20e165d4f3c27c5","verification":[{"status":"passed","summary":"フロント単体189件、TypeScript型チェック、pre-commitのruff・mypyに合格"},{"status":"passed","summary":"位置照合の追加前にDB不要のPythonテスト129件に合格。最終HEADで再検証中"},{"status":"not_run","summary":"最終HEADの規約検査、専用DBでの全セル照合とPython結合試験、両モードのbrowser-authは独立ジョブ結果待ち。push・PR・CIは未実施"}]}