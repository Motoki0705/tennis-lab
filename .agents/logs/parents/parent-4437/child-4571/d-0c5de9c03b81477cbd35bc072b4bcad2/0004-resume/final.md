[PR #4643](https://github.com/Motoki0705/tennis-lab/pull/4643) をreadyで作成しました。

- 承認済みpose 501件の移行と全224,362 frameの照合を完了しました。移行前後のpayload digestは一致しています。
- 3出自の実データ計6 clipで両レビューの表示を確認しました。関節点のないraw 59件は人物枠のみ保持しています。
- 関連pytest 205件、Node 18件、規約テスト373件、pre-commitが合格しました。
- **未解決**の統計テスト1件は、#4570担当の旧reader呼び出しで失敗しています。

PRとmainの全体CI比較を独立jobに渡しました。再開後に差分を確認し、PRへ結果を追記します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T210737Z_ebb9688da877_i4571-ci-compare"]},"pr":4643,"head":"ba306188d3eb5f897dfe30268a7e2fb7489faa50","verification":[{"status":"passed","summary":"pose 501 clipの移行・全frame照合と両レビューの実データ6 clip読込に成功。Web events 1,034 clipの照合済み"},{"status":"passed","summary":"関連pytest 205件、Node 18件、prepush 373件、pre-commit合格"},{"status":"failed","summary":"#4570担当の統計処理でtest_pose_integrity_and_frame_alignmentが旧reader呼出しにより失敗"},{"status":"not_run","summary":"PRとmainの全体CIを手動起動済み。失敗差分の確定待ち"}]}