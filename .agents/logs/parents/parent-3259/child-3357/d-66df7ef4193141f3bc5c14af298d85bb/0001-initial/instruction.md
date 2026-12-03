# 担当: 共有GPU queueに実行時間の見積もり付き予約と予定表示を加える

担当Issueの本文（目的・範囲・対象外・Acceptance checklist）に従って実装する。方式は下の付録（親 #3259 の調査担当 survey-queue の報告）の「GPU 予約の設計」と「実装順・受入・判断事項」の1・2を基本とする。

## 決定済みの方針（親の判断。人間の判断で変わった場合は継続指示で伝える）
- 予約は同一FIFOの末尾。固定時刻予約・優先枠・backfill は実装しない。
- 開始期限での自動失効はしない。経過待ちを表示する。
- 見積もりは Skill 上、委任する本番学習・全件計測で必須、短い smoke・既存の自動呼出し・人の手動投入は任意。CLIでは任意引数のまま（旧caller互換）。

## 進め方・判断の範囲
- 稼働中の共有queue（repo root の `.training_queue/`）と queue worker には触れない。テストは一時ディレクトリの隔離queueで行う。稼働中のbashスクリプトを同じinodeで上書きしない前提を崩さない。
- 既存のqueue E2E（tests/e2e/skills/test_training_queue.py 等）と配布版の検証を再利用する。GPUは使わない。
- CPU local job の資源要求・aging は別の子が担当するので触れない。
- 成果: ready PR（日本語、`Closes #<担当Issue>`、`Refs #3259`）、受入条件ごとの証拠。最終報告にPR番号・完全なHEAD・検証結果。

## 付録: survey-queue の報告（2026-12-03、基準 47593f9）

#3259 E は、**既存の共有 FIFO に実行時間の見積もりを付けて予約する方式**を推奨します。実行内容と予算が合意済みなら、先行ジョブがあってもその場で登録します。順番と GPU の排他は既存のキューが守り、他の親は `list` と `status` で開始・終了の見込みを確認できます。

調査基準は `origin/main` と一致する `47593f914101d0d3266cf0983eb0c24bb27f79a8`、作業 branch は `codex/parent-3259-issue-3259-survey-queue` です。このターンはコードと履歴の読み取り調査で、以下の実装・E2E・導入効果は未検証です。

### 空き確認の往復が発生した理由

FIFO はすでに、公開済みの先頭ジョブを、必要な枠が取れ次第開始します。`half` は最大2件、`all` は排他で、待機中の先頭を後続は追い越しません。現行 `add` はコマンドと `--name`、`--provider`、`--session`、`--issue`、`--resource`、`--idempotency-key`、実行フラグを受け取ります。`status` は稼働・件数、`list` は実行順・枠・PID・状態・待機理由を表示します。予定時刻の欄はありません。CUDA Actions は同じ GPU ロックを共有しますが、Actions の学習キューは別ディレクトリで、手動 CUDA テストは共通ロックを5秒で取れなければ失敗します。FIFO の順番は各キュー内の契約です。 [training_queue.sh:567](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L567) [training_queue.sh:1420](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L1420) [training_queue.sh:1516](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L1516) [enqueue_training.sh:94](https://github.com/Motoki0705/tennis-lab/blob/47593f9/scripts/github_actions/enqueue_training.sh#L94) [local-gpu-tests.yml:70](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.github/workflows/local-gpu-tests.yml#L70)

#2702 では、**本番ジョブは空きを確認してから投入する**と当時の要件合意に明記されていました。親の `primary_turn2.md` は投入直前に他ジョブがあれば `needs_parent` と指示し、第3〜7ターンでも同条件を継続しました。#2707 の専有中に #2702 は投入0件で **03:22:47 JST** に戻り、先行ジョブは **03:39:53** に終了、#2702 の最初の登録は **03:41:31** でした。約19分のうち約17分は先行ジョブの残り時間です。予約で省けるのは空き確認と再指示の往復で、先行ジョブの実行時間は待ちとして残ります。親は掲示板用の `info_gpu_plan1.md:1` で「5〜6時間の見込み」と「後ろに並べてよい」を共有していました。先行ジョブを押しのけない順序は既存 FIFO が担い、予定の共有は人手に頼っていたと判断します。 [#2702 の要件合意](https://github.com/Motoki0705/tennis-lab/issues/3178#issuecomment-7317769383) [初回の投入指示](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2702/child-2702/d-71c56bd6917a44c7a1001efede2b151e/0005-resume/instruction.md#L14) [投入0件の報告](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2702/child-2702/d-71c56bd6917a44c7a1001efede2b151e/0006-resume/final.md#L3)

直近7日間に公開された委任710ターンを語句検索し、#2707 でも本番速度計測に同じ空き条件を確認しました。同じ親は短い smoke・build には末尾への登録を許可し、後の速度再計測では実行時に外部 CPU 負荷を測る条件を明記していました。この2親で運用を確認できましたが、全体への普及度は未確認です。速度計測に必要な実行時の負荷確認は、予約後も計測側で扱います。 [#2707 本番の指示](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2707/child-2707/d-04f70793e4ec4bd3b8ecf3f18bd23688/0002-resume/instruction.md#L37) [短いジョブの指示](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2707/child-2707/d-04f70793e4ec4bd3b8ecf3f18bd23688/0011-resume/instruction.md#L25) [速度再計測の条件](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/logs/parents/parent-2707/child-2707/d-04f70793e4ec4bd3b8ecf3f18bd23688/0017-resume/instruction.md#L26)

### 履歴から再集計した待ち時間

| 対象 | 待ちを計測できた件数 | 中央値 | P90 | 最大 |
|---|---:|---:|---:|---:|
| 共有 GPU キュー、11/26 12:35〜12/03 12:35 JST | 244 / 終端308件 | 18分49秒 | 3時間57分 | 6時間37分 |
| CPU local job、#3060 merge〜12/03 12:35 JST | 468 / 登録495件 | 0秒 | 14分46秒 | 9時間57分 |
| うち pre-push コマンド | 183 / 登録189件 | 0秒 | 14分47秒 | 2時間36分 |

GPU は `.training_queue/control/completions/` をジョブ ID で `.training_queue/repro/*[local path]` と結合し、登録から `captured_at` までを開始待ちの近似としました。残り64件は取消で開始記録がありません。Actions 側の別キューの実績と、過去の各待ちの原因内訳は未確認です。#2702 の掲示板見積もりと照合できる PT16 全件精度は、Swin-L が約90分の見込みに対して約77分、ViT-L が約180分に対して約140分でした。見積もりの精度はこの2件では一般化できません。 [training_queue.sh:735](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L735) [PR #3197](https://github.com/Motoki0705/tennis-lab/pull/3197)

CPU は `[local path]` の `resources.wait_seconds` と `output.log` を集計しました。正の待ち177件のうち、CPU とメモリの両方が待機理由に出たものが123件、CPU のみ37件、メモリのみ17件でした。枠取得前の取消24件は待ち分布から外しています。#2702 の `codino-knowledge-node-prepush` は **4,879.7秒待ち・取得後78.6秒**、#3101 の `pr3219-prepush` は **4,849.7秒待ち・取得後82.2秒**でした。`i3228-cpu-scale` は8 CPU枠・18 GiBを要求し、**9時間57分待つ間に後発105件が先に枠を取得**しました。後発が先に起動できる現行方式で長い待ちを観測した事例です。105件すべてが遅延の原因だったかは未確認です。 [PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219) [local_jobs.py:630](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/parent/local_jobs.py#L630)

#3049／PR #3060 は、同一 Linux UID の前景 pytest と detached job が共有する CPU・メモリ枠を導入済みです。12 vCPU の既定は10枠で、メモリは物理 RAM の2/3です。CPU とメモリの両方が収まるジョブを入れ、プロセスグループか cgroup が空になるまで枠を保持します。投入順を記録する待ち行列はありません。PR の回帰検証は確認できました。同条件でのピーク PSI・swap・監視生存の比較結果は未確認です。 [local_resources.py:79](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/lib/local_resources.py#L79) [local_resources.py:198](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/lib/local_resources.py#L198) [PR #3060](https://github.com/Motoki0705/tennis-lab/pull/3060)

### GPU 予約の設計

- **登録・更新・実績。** `add --estimate-seconds N` で正整数の実行見積もりをジョブのヘッダーに保存します。単位は秒で、キュー待ちを含めません。ジョブ ID を指定する `set-estimate` で待機中・実行中の見積もりを更新できるようにし、実行開始からの総秒数を指定します。初回値、更新値・更新時刻、実行開始、検証済みの終端時刻を記録します。終了時の小さな completion record に初回値と開始時点の値を残し、実績との差を履歴の整理後も計算できるようにします。取消・起動前失敗・短期失敗は成功実行の誤差と分けます。
- **予定の表示。** `list --schedule` と `status --schedule` に、Issue・枠・順番・経過待ち・見積もり・開始／終了予定・算出時刻を出します。各枠の残り時間を起点に FIFO 順で計算し、`half` は1枠、`all` は2枠の解放を待ちます。旧ジョブの所要不明や見積もり超過が後続の予定を左右する場合、その予定は `unknown` と理由を表示します。停止中の worker、D: 容量待ち、終了処理、説明できない共有ロック待ちも同様です。表示範囲はローカルキューで、別キューや raw CUDA CI の今後の利用は予測できません。
- **順序と互換性。** 予約は同じ FIFO の末尾に置きます。初回見積もり付きの登録だけ request hash を拡張し、見積もりなしの旧リクエストは現行ハッシュで再送できます。更新はジョブ ID に付く原子的な記録とし、実行内容・初回登録の同一性・順番を変えません。同じキーでの再送は元の `queued: <job>.job` を返し、親の `wait.kind: "queue"` と終端照合につなぎます。旧ジョブはファイル名・履歴を維持し、欠けた時刻は不明扱いとします。稼働中の bash を上書きせず、ジョブが終わってから worker と配布 bundle を切り替えます。 [training_queue.sh:625](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/training_queue.sh#L625) [queue_history.py:163](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/training-queue/scripts/queue_history.py#L163) [worker_wait_sources.py:185](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/parent/worker_wait_sources.py#L185)
- **運用。** 親は委任前に共有 worker の稼働を確認します。子は合意済みのジョブを安定したキーと見積もりで登録し、返った `.job` ID を待機宣言します。混雑だけを理由に親へ返す条件は委任テンプレートから外します。計測同士の依存や parity は従来どおり前段の結果で判断します。 [workers.md:99](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/skills/parent-session/references/workers.md#L99)

固定時刻の予約や予約優先枠は、別キューと CUDA CI も同一計画に参加させる必要があるため見送ります。GPU backfill も初回は見送ります。先頭の `all` が片枠の解放を待つ間に短い `half` を入れる余地はありますが、見積もり超過で先頭を遅らせます。再検討の条件は、空き枠の実測と、先行予約を遅らせずに収められる実行上限の根拠が揃うことです。 [Slurm の固定時刻予約](https://slurm.schedmd.com/reservations.html) [Slurm の backfill と時間上限](https://slurm.schedmd.com/sched_config.html#backfill)

### CPU と実行先の採否

- **要求量の適正化を部分採用。** 単独の `scripts.ci_metrics.prepush` は既に `pytest -n 0` を指定します。detached では汎用コマンドとして既定4枠・9 GiBを取るため、この入口は既存の指定で **1枠・3 GiB** を初期値にできます。履歴上も、1枠・3 GiBの80件は待ち P90 が7分11秒、4枠・9 GiBで枠を取れた51件は50分06秒でした。実行時刻と対象が異なる観測値です。同じ HEAD・ノード集合の待ち＋実行時間とピークメモリを比較して採用し、A の pre-push 方針と合わせます。 [prepush.py:235](https://github.com/Motoki0705/tennis-lab/blob/47593f9/scripts/ci_metrics/prepush.py#L235) [local_pytest.py:106](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/lib/local_pytest.py#L106) [local_jobs.py:544](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.agents/ops/parent/local_jobs.py#L544)
- **短時間専用枠は見送り、aging は別 Issue 候補。** 固定枠は空いていても通常ジョブの使える枠を減らします。先に要求量を適正化し、それでも長い追い越し待ちが再現するなら、一定時間を超えた最古の待機ジョブが入れるまで、そのジョブと競合する後続の新規取得を止める方式を比較します。CPU・メモリの両方を対象にし、既存 lease の解放と待機者の取消・消失を検証します。
- **実行先の選択を部分採用。** 共有資産やホスト固有条件を要しない全件 CPU 回帰は、A と合わせて既存の GitHub-hosted CI の10分割を使います。ローカル資産、実機 CUDA、同機種の速度比較は対応する既存入口で検証します。#3101 の18〜24分は事例値です。実行先の自動切替は、資産の同一性、環境、認可と費用を判定する追加機構が必要なため見送ります。 [#3259 の #3101 観測記録](https://github.com/Motoki0705/tennis-lab/issues/3259) [ci.yml:168](https://github.com/Motoki0705/tennis-lab/blob/47593f9/.github/workflows/ci.yml#L168) [GitHub-hosted runner の仕様](https://docs.github.com/en/actions/how-tos/write-workflows/choose-where-workflows-run/choose-the-runner-for-a-job)

### 実装順・受入・判断事項

1. **予約登録と履歴を実装。** 対象は `training_queue.sh`、`queue_history.py`、`src/utils/training_queue.py`。同時登録、同一キーの再送、登録直後の中断、見積もり更新と終端の競合、旧ジョブ・整理済み履歴を検証します。
2. **見込み表示と運用を接続。** `training-queue/SKILL.md` と `parent-session/references/workers.md` を更新し、`install_queue_bundle.sh` の配布境界を検証します。固定時刻の単体テストと、一時ディレクトリ・実 `flock`・CPUだけのダミーコマンドによる E2E を使います。受入は、先行 `half` が動く間に専有ジョブを登録でき、後続 `half` がそれを追い越さず、CUDA CI 相当のロック・D: 拒否・取消時にも二重起動や早期解放が起きないことです。既存の `test_all_is_exclusive_and_preserves_local_fifo`、`test_idempotent_add_concurrent_callers_execute_once`、`test_installed_queue_runs_outside_repository_with_system_python_only` を再利用できます。実装と回帰・E2E の工数は **2〜3作業日程度の見積もり**です。 [queue E2E](https://github.com/Motoki0705/tennis-lab/blob/47593f9/tests/e2e/skills/test_training_queue.py#L970) [配布版の検証](https://github.com/Motoki0705/tennis-lab/blob/47593f9/tests/integration/github/test_local_gpu_actions.py#L261)
3. **導入後に Heavy 研究1件で比較。** 空き確認目的の差し戻し、実際の資源待ち、登録時の開始見込みと実績の差、実行時間の見積もり誤差を記録します。#2702 を比較元にし、ジョブ構成・混雑・先行ジョブの違いを明記します。CPU 側は要求量変更の前後で短いジョブの P90 と長いジョブの待ちを確認します。

人間に確定してもらいたい選択は3点です。

- **予約の優先度。** 同一 FIFO を推奨します。指定時刻の優先確保が必要なら、共有ロック全体の運用を別に合意します。
- **最大待ち。** 初回は自動失効なしで、経過待ちを表示する案を推奨します。開始期限を越えたら取り消す要件がある場合は、必要なジョブだけが指定できる期限を別途設計します。
- **見積もりの必須範囲。** 委任する本番学習・全件計測は Skill で必須とし、短い smoke、既存の自動呼出し、人の手動投入は任意とする案を推奨します。全 caller に必須とする案は、算出元と移行が揃った時点で比較できます。

