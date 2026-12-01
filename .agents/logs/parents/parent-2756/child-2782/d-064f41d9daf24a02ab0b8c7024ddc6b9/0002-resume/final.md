回帰スイートで失敗した4件の原因を解消しました。旧モジュール検査と、履歴版の候補ストア読込・現行版でのキャッシュ無効化を検証するテストを更新し、対象2件と Ruff・mypy が通過しました。

注釈テスト2件は共有 Python 3.11.15 に `os.pidfd_open` がないため失敗していました。共有依存を参照する一時 Python 3.11.17 環境で、指定の回帰スイートを再実行しています。

実データ監査では frozen V4 と `projects.json` の69 clipすべてで時刻が一致し、829ファイルのハッシュ照合が通過しました。変更は指定 branch にステージ済みで、回帰結果の確認後に commit・push・PR 作成へ進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T005510Z_0a193e330f7f_phase1-regression-native"]}}