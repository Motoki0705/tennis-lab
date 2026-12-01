# PR #3067 の正式レビュー（round 1）: major 5件の修正

5件とも採用する。同じPR・同じbranchで修正してpushし、新しい完全HEADと検証結果を報告して `done` を返す。

## レビューの要約（参考）

PR #3067 の指定HEAD、全文差分、mainを照合し、マージを止める問題を5件確認しました。#3052 の公開記録では修正HEAD `68890bee` を確認できました。提示された再合意後の状態は、旧majorを履歴へ移して同じrunで再レビューする分岐に該当します。実runの保存証跡の照合と再開は未実施です。

## 指摘1: 再束縛後に修正HEADへ進むとレビュー対象の比較を照合しなくなる

静的な推論です。major対応の `verify_continuation()` と自動修正成功時の `Engine.repaired()` は `rebound_head` だけを更新します。以後、続行時とマージ直前の比較検査は `head_sha == rebound_head` が偽になるため、修正HEADを固定したままmainにPRの祖先コミットが入ってmerge-baseが変わっても、変化後の差分を再確認せずにマージできます。また、修正前に比較の変化を検出しても、通常の進行ではその理由が `start_repair()` に渡ります。確認済みの修正HEADと比較を一緒に保存し、以後の比較変更は再束縛を求める停止にしてください。現行E2Eは修正push後にbaseが変わるケースを検査していません。[続行時の照合](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/review/progression_rebind.py#L416) [マージ前の比較](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/review/progression_backend.py#L266) [修正結果の反映](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/review/progression.py#L905)

## 指摘2: 既存PRの作成workerを後付けする際に元のIssueとPRを証明できない

静的な推論です。`record-worker-run --existing-pr` は終了済みrunnerから委任ID・branch・worktreeを取り出し、現在のworktree HEADとPR HEADが一致すれば、その値で新しい委任記録を作ります。`validate_run()` は同じrunnerから転記した値を照合するため、そのrunnerが対象Issueを担当したことや、対象PRのHEADを作ったことは確認できません。過去のrunnerが使ったbranch・worktreeを別の作業で再利用した場合、元の委任が未登録か別の終了済み親に属していれば、そのrunnerを新しいPRの自動修正に結び付けられます。当時の委任・実行証跡から対象Issueと作業成果の対応を確認し、別の作業を終えたrunnerを同じworktreeから指定しても拒否するテストを追加してください。[後付け登録](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/parent/manual_workers.py#L368) [既存登録との重複検査](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/parent/session.py#L171)

## 指摘3: 記録専用runは再合意や権限取消しの後も旧根拠でマージを送信できる

静的な推論です。再束縛した通常PRは `store.operation(self.key)` の中で権限を再照合してマージします。記録専用の `merge_knowledge()` はマージ送信同士の排他だけを取り、`human()` の権限確認後に閉鎖先・CI・mainを照会してからPUTします。その間に同じ親の `agree` や `basis-revoke` が完了しても、旧実行根拠でマージが送信されます。記録専用の再開経路でも、親操作ロックの下で最終権限確認から送信までを直列化し、照会中に権限が失効した場合に送信を止めるテストが必要です。[通常PRの排他](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/review/progression_backend.py#L654) [記録専用PRの送信経路](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/review/progression_backend.py#L718)

## 指摘4: 再束縛が失敗してもdispatcherの修正権限が先に永続化される

静的な推論です。`apply()` はcontroller lockとPR leaseを保持しますが、`bind_workers()` が各PRの `register_progression()` を呼び、修正権限を親レジストリに即時保存します。後続PRの登録や最後の `state.json` 保存が失敗すると、runは旧権限・旧workerのまま、レジストリには新しい修正権限が残ります。修正権限を利用する `require_registration()` は再束縛済みrunの保存を確認しません。再束縛の確定と修正権限の有効化を一体にし、途中失敗時に確定前の権限が有効にならないことを検証してください。[保存の順序](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/review/progression_rebind.py#L374) [修正権限の保存と利用](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/dispatcher/repairs.py#L108)

## 指摘5: 事前検査のreadyと本実行の判定が一致しない

静的な推論です。`review-preflight` は選択PRの作成workerと作業対象を検査しますが、本実行の `record_results()` は同じIssueを閉じる別branchのopen PRも調べて拒否します。また、同じ親の記録専用runを `registered(..., allow_knowledge_transfer=True)` が除外する一方で、事前検査は `transfer_parked()` の停止段階・merge intentの条件を検査しません。どちらも同じ状態で事前検査が `ready=true` を返し、本実行が拒否する例です。拒否条件を副作用のない共通判定へ切り出し、現行の診断文テストに加えて、同じ入力を両入口へ渡して判定と拒否理由を比較してください。[事前検査](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/parent/review_handoff.py#L239) [成果登録のbranch検査](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/parent/session.py#L1835) [記録専用runの移管条件](https://github.com/Motoki0705/tennis-lab/blob/f1b0f28351d14cafee2df66c6c2bd855f2234143/.agents/ops/review/knowledge_progression.py#L183)

## 親の方針
- 権限・比較の照合は、安全側に倒す。曖昧な状態では、理由つきで停止して再束縛を求める。
- 指摘4: 再束縛の確定と修正権限の有効化を、1つの確定点にまとめる（例: run側の確定を正本にし、レジストリの権限はその確定を参照して有効になる）。
- 指摘5: 事前検査と本実行は、副作用のない同じ判定関数を使う。同じ入力を両方の入口に渡し、判定と拒否理由が一致することをテストで確かめる。
- 各指摘に、指摘が挙げた失敗の順序を再現する回帰テストを付ける。
