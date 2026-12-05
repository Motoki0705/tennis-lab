WSL 再起動前の監視は、再開試行を LSF に投入する前に停止していました。初回スモークの LSF 3555 は Drive と meiji-ia の両方で完了を確認し、再開元の step 1 checkpoint の SHA-256 も一致しました。

同じ試行名・設定・HEAD `e19cf055d5c41417b3fb229124380d05758edd81` で新しい local job を起動しました。監視は稼働中で、LSF の投入受領票を待っています。試行完了後に loss、optimizer、scheduler、乱数状態を初回試行と照合し、一致を確認してから本番学習へ進みます。[復旧記録 #3445](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7427772255) · [PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T000027Z_903acc96d80a_i3445-tool-resume"]}}