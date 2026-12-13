#4512 を `6d8867c6d` にコミットしました。最善推定の既定表示、strict への切り替え、推定入力の印、strict のみの試合への案内を実装しました。

- Python 対象31件、フロント単体184件、起動6件、型検査、lint、ビルド、pre-commit に合格しました。
- 一時 PostgreSQL と招待制 API を使ったブラウザ確認に合格し、合成試合の画面3枚を保存しました。
- 一覧の公開条件は従来どおり strict を基準としています。本番環境には触れていません。

**独立ジョブ3件の結果待ちです。** 規約テスト、Web 全137件、ブラウザ48件を起動しました。再開後に結果を確認し、push と ready PR 作成を進めます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T175211Z_6c1d60889a13_p4512-prepush","20261212T175212Z_210323125fbb_p4512-web","20261212T175212Z_dd9fc5b10c95_p4512-browser"]},"pr":null,"head":"6d8867c6da94ee0aca281bea028a78653c159cc0","verification":[{"status":"passed","summary":"Python対象31件。GT・hybridの両世代、annotated_sequence、旧v19、推定入力の整合性、日本語表示5件を検証"},{"status":"passed","summary":"フロント単体184件、起動6件、型検査、lint、デモ・APIビルド、pre-commitに合格"},{"status":"passed","summary":"一時PostgreSQL 17の合成試合を招待制APIからChromiumで確認。最善推定でバックのミス率100%に推定印、strictでは算出不可、strictのみの別試合では理由を明示。画面3枚をコミット済み"}]}