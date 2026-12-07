# ワーカーの委任と統合

## Issueと担当を決める

「推論を高速化し品質を維持する」は一つの成果。実装と品質比較を別ワーカーに任せ、劣化が見つかれば同じIssueに調査担当を足せる。一方、比較で手法の採否を決めてから本番導入するなら、採否を確定する地点で子Issueを分ける。

正式な直属子があれば `--child` は対象の子番号。上位親も直属子もないIssueでは、自身の番号を指定する。親が直接実装する場合は専用worktreeで変更し、作成したPRに受入条件ごとの証拠を揃える。新しい子を作る場合は、受入条件と先行依存を [子Issueの書式](../../../ops/issues/README.md#本文) で定める。同じ子の作成を再送するときは同じkeyとspecを使う。

## 委任時に許可する分岐

結果に応じて手順が分かれる作業では、親は作業範囲・受入条件とともに、次の項目を委任時の具体指示に書く。

- 判定に使う証拠（終了値、ログ、測定値、hash・receiptなど）と、次へ進む条件。
- 結果ごとに許可する操作、変更できる条件とその範囲、分岐ごとの再試行回数の上限。合意済みの資源・費用の上限があればその値。
- 停止条件と、各分岐や停止時に返す証拠、その保存先。

委任で分岐を許可できるのは、既存の合意・権限・費用上限の範囲内に限る。ワーカーはその範囲内で、当該操作に必要な関門（正式レビュー・受入・parity・hash照合など）を満たしたことを証拠で確認してから、宣言済みの分岐を自律的に実行する。
宣言した停止条件に達したら作業を止め、観測結果と未達・未実行の理由を返す。
証拠の不足・不一致、宣言にない失敗、上限を超える追加試行、既存の合意・権限・費用上限を広げる必要など、親の判断が必要な場合は、該当する操作を止め、`needs_parent` で観測結果と必要な判断を返す。
目的・受入条件・予算が変わる場合は [人間との再合意](finish.md#人間の判断を待つとき) に回す。追加計測と原因調査は [関門不合格と原因調査](finish.md#関門不合格と原因調査) に従う。

例えば、build のログで workspace 不足を確認できた場合に限り、workspace の上限を 2 GiB から 4 GiB に変えて1回だけ再試行する。再試行でも build が失敗したら停止する。
build 成功時だけ parity へ進み、parity 合格時だけ全件計測へ進む。build と parity のログ・終了値をジョブの出力先に保存し、報告で参照を返す。

同じ固定入力と資源枠で連続する段階（smoke・build・parityなど）は一つのジョブにまとめてよい。各段階の結果・終了値・固定HEAD・照合に使うhashやreceiptを保存する。
資源枠を変える場合や新たな判断が要る境界ではジョブを分け、[既存の待機宣言](#ローカルqueue長時間コマンドの待機) で結果を受け渡す。
再開時は保存した証拠を固定条件と照合し、実行済みの段階と消費した再試行回数を確認して続ける。

## 委任と受領

親は目的・範囲・受入条件を子Issueに書く。ワーカーが進め方を決める。
Claude Code・Codex・agyの手動親と自律親は、起動と受領に同じ操作を使う。

```bash
tl parent --parent 1216 delegate --child 1217
tl parent --parent 1216 receive-worker
```

`delegate` は専用branch・worktree・共有入力・venvを準備し、起動を確認して返す。
別の担当を足す場合は `--worker quality` を指定する。比較などで基準commitを揃える場合は `--from BASE_SHA` を使う。
先に予約した専用worktreeも照合して使える。子Issueにない文脈は `--instruction-file FILE` で渡す。
調査だけを任せる場合は `--planning` を指定する。

`receive-worker` は親Issueの全担当から次の未受領結果を返す。返る内容には `event.kind`、結果ID、最終報告本文、報告されたPR・完全HEAD・検証結果、次に取れる操作がある。通知から受け取る場合も `--result-id ID` に同じIDを指定する。時間満了は終了値124で、同じ指定で再度待てる。自律親が作業枠を返して待つ場合は `--park` を付け、返った `workflow_report` を親ターンの最終文にする。

続きや質問への回答は `delegate --child 1217 --resume --result-id ID --instruction-file FILE` で同じ担当に渡す。調査への判断を結び付ける場合は `--plan-action approve`、`investigate` または `reject` を加える。同じIssueに複数担当がいる場合は担当名も指定する。
起動応答を失ったときは結果IDと入力をそのまま使い、同じ依頼の起動記録を確認する。

補助担当のcommitや測定結果は統合担当が取り込み、統合HEADを検証する。親は実装やblocker修正の報告と受入条件を照合し、[レビューとマージ](review.md) に進む。稼働状況は `tl worker-status` で確認でき、担当を停止するときは `stop-worker` を使う。実行証拠が不足している場合は [復旧](recovery.md) の手順で元のrunを照合する。

**未マージの依存PRを土台にする場合**は、`stacked_on` の全headを取り込み、実際に積んだ境界commitを保存する。依存先が一つなら先行branchを後続PRのbaseにする。先行PRのマージ後、cleanな後続worktreeでその境界から後続のcommitだけをmainへ載せ替え、PRのbase・差分・ローカル検証を新HEADで確認する。先行がsquash mergeされても、保存した境界を使える。

## ナレッジ記録PRの作成

作業者は、独立した実験・文献の記録と、run同梱の再現専用Python・シェルを、最初から記録専用PRにまとめる。

- 記録だけで受入条件を満たすIssueは、記録PRに `Closes #<issue>` を書く。
- 実装に付随する記録PRは、`Refs #<issue>, #<実装PR>` のように対象Issueと実装PRを参照する。受入条件を満たす実装PRにclosingを置く。
- 実装と混在する差分、Web UI・検査器・スキーマ・レジストリ（`deployments.yaml` 等）・保存規則・CI設定の変更、本番チェックポイントと一体の採用根拠は、通常PRの正式レビューで扱う。

記録専用PRの本文では、`## 実行証拠` の節に `json` のコードブロック1つだけを置く。補足は別の `##` 見出しの節に書く。

`head_sha` は検証したPR HEADの完全SHA。run同梱の再現スクリプトを追加・変更した場合や、実行結果が受入条件の場合は、実際のコマンド、終了値、結果を書く。`result` には受入条件に対応する測定値・出力や実行ログの参照を含める。

````markdown
## 実行証拠

```json
{
  "head_sha": "0123456789abcdef0123456789abcdef01234567",
  "status": "passed",
  "command": "bash knowledge/runs/example/repro.sh",
  "exit_code": 0,
  "result": "評価32件が完了し、指定された全出力を生成した。"
}
```

## 実行の補足

評価条件とログの保存先は、記録ノードに記載した。
````

実行を伴わない受入では `{"head_sha":"0123456789abcdef0123456789abcdef01234567","status":"not_required"}` を同じ形式で記載する。HEADを更新したら、実行や受入の照合を新HEADで済ませてから、この節を更新する。

## ローカルqueue・長時間コマンドの待機

[共通のワーカー指示](../../../ops/parent/worker_prompt.md) が、最終メッセージ末尾の `PARENT_RESULT` の形式を定める。親が書く具体指示も、投入／push／長時間ローカルコマンド起動までの作業と、結果を受け取ってからの作業に区切る。

- 通常PR・blocker修正では、PR CIを使用しないため、変更箇所と影響範囲の回帰・再現・受入条件に対応するテストをローカル検証に指定する。workerはローカル検証・pre-commit・規約テストを通してpushし、ready PRの番号・完全なHEAD・検証結果を報告して `state: "done"` を返す。正式レビューとコンフリクト時の自動修復・マージは [レビュー進行](review.md) が担当する。
- push前の規約テストは、ターン内に終わる見込みがあり共有資源枠を即時取得できる場合に `--no-resource-wait` 付きで実行できる。枠待ち（終了値75）、長時間の見込み、または同オプションが未導入の場合は `tl parent-local-jobs start --name prepush -- .venv/bin/python -m scripts.ci_metrics.prepush` で同じHEAD・選択条件を投入する。規約テストの見積もりに未対応のCLIでは `--cpu-slots 1 --memory-mib 3072` を `--` の前に明示する。workerは `job_id` を `kind: "local"` で宣言し、結果を受け取ったターンで成功を確認してからpushする。
- 計測の例「条件AとBを共有queueに投入し、両方のjob IDを宣言して終了。結果を受け取ったターンで集計して記録する」
- 長時間ローカル検証の例「固定入力での再現テストを `tl parent-local-jobs start` で起動し、`job_id` を `kind: "local"` で宣言して終了。結果を受け取ったターンで成否を確認する」

親CLIが待機宣言を検査する。監視はユーザーのsystemd transient serviceで実行する。GitHubとCodexのCLI認証は、そのユーザーの設定を使う。queueは宣言した全jobの終端を待ち、終了状態・ログ・取得できた出力先をまとめて一度だけ渡す。`local` は [local_jobs.py](../../../ops/parent/local_jobs.py) がGPU queue枠を消費せず独立したsystemd user transient service（`tennis-lab-local-job-<job_id>`）として実行するため、worker終了や共通ランナーのプロセス回収後も継続し、監視が全jobの完了を待って `exit_code`・`log`・`log_excerpt` をまとめて一度だけ渡す（保存先は `PARENT_LOCAL_JOBS_DIR` または `<state_dir>/local-jobs`）。再開が必要で枠が埋まっているときは、CLIが結果を保存し、空き枠を取得して再開する。[自動再開の上限](../../../ops/parent/README.md#自動再開の上限)や人間の判断が返ったら、理由と成果を照合し、続行するときは手動でワーカーを再開する。

共有queueの `worker: RUNNING` は親側が委任前に確認する。停止中なら親側の独立したサービスで `training_queue.sh serve` を起動する。委任した子はworktreeから `add` を行い、queue workerを起動しない。子の共通ランナーは終了時に子孫を回収するため、子から起動したqueue workerと実行中jobも停止する。終了値143では、子の終了とqueue workerの停止が同時刻か確認する。専用のqueueを使うなら、親CLIの `TRAINING_QUEUE_DIR` を起動前に指定して子と共有する。

実行内容と予算が合意済みなら、GPUが混雑していても子はその場でFIFOの末尾に登録し、返った `.job` IDを `wait.kind: "queue"` で宣言する。委任する本番学習と全件計測には `--estimate-seconds` を付ける。短いsmoke、既存の自動呼出し、人の手動投入では任意。前段の結果に依存する計測の投入条件は具体指示に記す。開始・終了の見込みは [training-queue の予定表示](../../training-queue/SKILL.md#estimating-and-observing-the-schedule) で確認する。

自律親も `receive-worker` で系列の結果を受け取る。コンフリクト等の自動gate修正は専用JSONを受ける [レビュー進行](review.md) が扱う。

## Colabの長時間ジョブ

起動と異常終了・VM消失後の再開は、共通ランナー経由でCodex子（既定のmodel・effort）へ委任する。親は委任時に安定条件を指定する。子は最初の周期checkpointのDrive保存など、指定された条件を確認して終了する。その後は親が完了・異常終了・プロセスやVMの終了をイベントで監視する。環境準備と復旧は [tennis-colab](../../tennis-colab/SKILL.md) に従う。
