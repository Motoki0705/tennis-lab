正式レビューのmajor 2件を修正し、同じブランチへpushしました。[ready PR #3062](https://github.com/Motoki0705/tennis-lab/pull/3062)

完全HEAD `019e808783bfa9ee55696945645bca86f8a964e1`

- 台帳破損で残件を確認できない場合、公開再開はトップレベルに `error=journal_unavailable` を示し、終了コード2を返します。終了手順に `remaining_complete` と `error` の確認を加えました。
- `release --ended` はロック内で確定した世代を、終了結果の捕捉とcheckpoint保存に使います。同一セッションの再登録が先行する回帰テストで、世代2の保存と世代1の記録の保全を確認しました。

関連194ケースとpre-commitが通過しました。未公開659件を含む終了CLIは **4.92秒** で戻りました。PR CIは親のレビュー進行へ引き渡します。実運用の再計測はマージ後です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}