入力86項目・採録103行のうち、9項目が同じ4本を指していました。全103行を保ち、同一論文を1カードにまとめると、新規79本と既存カードへの追記2本になります。この81本を受入件数とするか、親の判断待ちです。 [#4384 の照合結果と一次資料](https://github.com/Motoki0705/tennis-lab/issues/4384#issuecomment-7627777824)

重複のない77項目のうち、TrackNet は登録済みで、採録理由と読書状態「未確認」を照合しました。残り76項目の登録と照合はローカルジョブで実行中です。再開後に結果を確認し、親の判断を反映して、全件照合・knowledge CI 相当の検証・PR 作成へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T165013Z_967e298ae0c4_issue-4384-import-3914"]},"pr":null,"head":null,"verification":[{"status":"passed","summary":"TrackNet 1本を登録CLIで登録し、採録先・入力の理由・読書状態 unverified を照合。比較元は 99302b2d20771f2215000ffdf8191338c55a80bd。"},{"status":"not_run","summary":"全件照合と knowledge CI 相当の検証は、独立ジョブの結果と同一論文4本の扱いが確定した後に実施する。"}]}