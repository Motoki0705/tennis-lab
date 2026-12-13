許可された HTTP テスト1件のみを修正し、`5cea2497562a29c4a4e1f26c4ebc8c85e3a828e5` にコミットしました。

- 関連24件、Node 17件、ruff・mypy が合格しました。5種類の変異も検出しました。
- `players/` の実装と同ファイルの他の10テスト関数は変更していません。
- [PR #4651](https://github.com/Motoki0705/tennis-lab/pull/4651) に #4643 での置換予定を明記しました。

規約テスト、回帰テスト、件数・変異検査を独立 job に登録しました。親の指示どおり、この待機ターンでは push していません。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T230525Z_ffead33d481f_i4570-prepush-5cea24975","20261212T230525Z_460cd7f6e939_i4570-regression-5cea24975","20261212T230525Z_b2882be82b9d_i4570-contracts-5cea24975"]},"pr":4651,"head":"0537776b144f2773183e01834806043a420ab026","verification":[{"status":"passed","summary":"未pushの5cea2497562a29c4a4e1f26c4ebc8c85e3a828e5で許可されたHTTPテスト1件のみ変更。関係24件、Node17件、ruff・mypy合格"},{"status":"passed","summary":"状態フィルタ・clip ID・raw表示・不正参照拒否の5変異を検出。対象関数以外のSHA-256とsrcツリーが修正前と一致"},{"status":"not_run","summary":"独立検証3件は結果待ち。成功後の再開ターンでpushし、同時期のmainと全体CIを比較する"}]}