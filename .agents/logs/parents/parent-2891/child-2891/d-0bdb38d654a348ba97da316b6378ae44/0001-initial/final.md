## 結論

観測期間は **2026-11-29 17:00〜12-01 09:29 JST**。B3・B5・B8の担当範囲では、次の3箇所に時間がかかっていた。

1. **再合意後の進行再開（B3）**。PR #2919 は `merge-continue` が実行根拠の変更を理由に拒否され、約 **8時間25分後** に親が直接マージした。後確認はマージの約1分後に完了した。8時間25分は拒否からマージまでの経過時間。 [PR #2919](https://github.com/Motoki0705/tennis-lab/pull/2919)
2. **レビュー依頼の受付（B8）**。11-30 12:00以降、`--wait` なしの前景 `review-request` は **中央値223秒、最大295秒**（6件）。Rust registryを含む世代の適用後の観測でも、前景2件は98秒・161秒だった。 [PR #3007](https://github.com/Motoki0705/tennis-lab/pull/3007)
3. **子Issueの作成（B8）**。11-30 12:00以降の前景 `create-child` は **中央値131秒、最大208秒**（6件）。Rust registry適用後に計時できた1件は151秒だった。

## 改善前との比較

| ID | 状態 | 改善前 | 現在 | 観測期間・データ源 |
|---|---|---|---|---|
| B3 | 残存 | 再合意、base変更、停止後に進行が止まり、手動マージと個別照合が発生 | 更新64 runのうち63完了、1件が major 判断待ち、実行中0。旧 `parent_wait` 18 run。実装PR 27件のうちゲート25、親の直接マージ1、経路不明1 | 全期間。進行状態、GitHub PR、transcript |
| B5 | 残存 | レビュー拒否2例。親Issueへの移行に17分・57分 | 同じ拒否文言を1回確認。閉鎖対象を持たない記録PRを含む依頼だった。standaloneから親Issueへの移行は0件 | 全期間。transcript、更新のあった親Issue候補7件のGitHubタイムライン |
| B8 | 残存 | `status` 27〜54秒、`delegate` 120〜126秒、`review-request` 159〜301秒、`register` 74〜96秒 | 現行世代の `status` は4.46〜4.66秒。レビュー依頼と子Issue作成には分単位の所要が残る。シェル終了失敗17件、CLIのエラー出力で確認した追加失敗3件 | 全期間のtranscript、現行世代の実測3回 |
| N1 | 新規 | 定量値なし | `active` 20件のうちGitHubで閉鎖済み13件。親recordの更新が48時間以上ないもの16件 | 調査時点のregistry、親record、transcript、GitHub Issue |

比較元は [#2891本文と計測追記](https://github.com/Motoki0705/tennis-lab/issues/2891#issuecomment-7260678046)。

## 詳細

### B3 進行とマージ後確認

- **旧 `parent_wait` 18 run**は観測開始前から更新がなく、うち12 runは11-29 00:00より前に更新が止まっていた。理由は `unfinished progression` 5、`main_ci_failed` 3、`checkout_interrupted` 2、`main_ci_cancelled_before_start` 2。`observation_failed`、`recovery_required`、`issue_not_completed`、`review_failed`、`target_stopped`、作成worker未登録が各1。更新時刻は `state.json` のmtimeを使った。保存イベント自体に時刻がないため、個々の停止の発生時刻にはtranscriptを使った。 [イベント保存 `progression.py:353`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/review/progression.py#L353)
- **マージ経路**は、mainへマージされた128 PRからログ・共有memoryと記録専用PRを除いた実装27 PRを照合した。ゲート25件は保存されたPRのHEADとmerge commitがGitHubと一致した。#2919はtranscriptの直接マージとGitHubの時刻が一致し、直前の進行記録は major だった。#2895はゲート記録も直接コマンドも確認できなかった。`mergedBy` は27件とも同じアカウントだった。11-30 12:00以降は実装16件すべてにゲート記録があった。 [PR #2919](https://github.com/Motoki0705/tennis-lab/pull/2919) · [PR #2895](https://github.com/Motoki0705/tennis-lab/pull/2895) · [ゲートのマージ照合 `progression.py:893`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/review/progression.py#L893)

| 経路 | 観測と現行コード |
|---|---|
| 再合意 | #2919で新規の直接拒否1件。旧 #2835 の状態にも同じエラーが残る。`merge-continue` は保存時の実行根拠と現在値を照合し、改訂後の再束縛経路がない。同じPR集合の後確認を再要求すると、古い確認runを再利用する経路も残る。 [継続時の権限照合 `merge_gate_impl.py:439`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/review/merge_gate_impl.py#L439) · [確認runの再利用 `post_merge.py:70`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/review/post_merge.py#L70) |
| stacked PRのbase変更 | 旧 #2798 は `PR branch or base changed`、#2794・#2803は非既定baseの修正試行を保存していた。観測期間中のmain向けマージ群で確認したbase変更は記録PRの2件。#2897は直接マージ後に後確認、#2904は変更後に記録専用ゲートで完了した。現行コードは保存済み `base_ref` を照合する。 [PR #2897](https://github.com/Motoki0705/tennis-lab/pull/2897) · [PR #2904](https://github.com/Motoki0705/tennis-lab/pull/2904) · [base照合 `progression_backend.py:219`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/review/progression_backend.py#L219) |
| self-task停止 | 更新されたrunに `target_stopped` が2件（#2865・#2876）。旧 #2829 も親待ちに残る。#2878の修正は、子Issueへ分割済みの親の旧self-taskを記録専用マージで扱う場合に適用される。 [PR #2878](https://github.com/Motoki0705/tennis-lab/pull/2878) · [停止照合 `progression_backend.py:257`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/review/progression_backend.py#L257) |
| CLI外でのresume・作成worker未登録 | 観測できた直接resumeは0件。作成worker未登録によるゲート停止は4イベント、2 PR（#2944・#2950）。作成workerを確定できないPRは、修正時に親への判断依頼となる。 [委任時の既存PR照合 `session.py:1431`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/parent/session.py#L1431) · [修正時のworker照合 `progression_backend.py:453`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/review/progression_backend.py#L453) |
| 自動修正失敗と手動マージ後の `release --ended` | #2896は11-29 18:35に#2895経由でmainへ入り、停止済みrunからの後確認引継ぎを追加した。期間中に後確認9 runが完了し、10 PRを確認した。#2756の `release --ended` は#2794の後確認不足で1回拒否され、その後#2794の後確認は完了し、担当も `ended` になった。#3025では別の修正失敗が1件発生した。閉鎖対象の変更を検出し、作成workerの対象PR照合で予約前に拒否された後、親の継続指示からゲートで完了した。 [PR #2896](https://github.com/Motoki0705/tennis-lab/pull/2896) · [PR #3025の成功CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46501317764) · [修正予約前の照合 `manual_workers.py:679`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/parent/manual_workers.py#L679) |
| `merge-knowledge` の事前検査 | #2969でテスト用mergeのbase不一致とPR本文の実行証拠JSON不足が別々の呼出で判明した。拒否2回は各19〜20秒で、3回目に受付された。後続の#3016は書式と拒否理由を明確化した。現行の登録処理は各検査で順に例外を返す。 [PR #2969](https://github.com/Motoki0705/tennis-lab/pull/2969) · [PR #3016](https://github.com/Motoki0705/tennis-lab/pull/3016) · [登録時の検査 `knowledge_progression.py:150`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/review/knowledge_progression.py#L150) |

### B5 レビュー時の役割・対象照合

11-30 19:04、#2903が実装PR #2951と閉鎖対象を持たない記録PR #2969を一緒に `review-request` し、25秒で `review requires related open PRs` を返した。旧 #2741・#2742 の移行はGitHubタイムライン上で観測開始前だった。現行コードはレビュー依頼時にPRの閉鎖対象と親の作業対象の積集合を照合する。 [対象照合 `review_handoff.py:98`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/parent/review_handoff.py#L98) · [PR #2969](https://github.com/Motoki0705/tennis-lab/pull/2969)

### B8 CLIの所要、失敗、304

| 操作 | transcriptの計時 | 現行世代の追加観測 |
|---|---|---|
| `status` | 4.1〜52.4秒、中央値14.2秒（42件、旧入口を含む） | #2891で3回。壁時計の中央値4.60秒、CPU 1.11秒、GitHub区間3.31秒。計測されたlock待ち0秒 |
| `delegate` | 成功時の所要を計時できた呼出0件 | 比較保留 |
| `review-request` | 全期間の中央値138秒（17件）。11-30 12:00以降は中央値223秒（6件） | Rust registry適用後、前景98秒・161秒、背景通知までの中央値149秒（3件） |
| `register` | 旧入口で20.1秒（1件） | #2891の登録成功を含むシェル呼出9.4秒（1件、再試行のラッパーを含む） |

- **失敗と再試行**。親に照合できたClaude transcript 9本から、親CLIを含む471呼出を抽出した。シェル・通知で確認した失敗17件は、終了値124/143が3、テスト用mergeのbase不一致2、実行証拠不足1、関連PR不足1、入力ファイル不足1、理由を復元できなかったもの9。ラッパーの終了値に表れなかったCLIエラーは、実行根拠変更・後確認不足・`parent registry changed during GitHub retrieval` が各1。同registry文言は別途読み出したログにも8出力あり、再掲を除いた実行件数は確定できなかった。`registry_mismatch` は #2951 の進行診断で1件、`rejected_before_start` は `inspect-worker` の結果で1件。`wait-worker` の `registry_mismatch`、単独の `registry changed`、`GitHub pages remained inconsistent` の直接失敗は照合できた範囲で0件だった。終了値を条件に読む自前の再試行ラッパーは23呼出、うち11-30 12:00以降18呼出。結果を結び付けられなかった61呼出があるため、失敗件数は下限。 [再取得時の競合 `tl-registry/src/main.rs:70`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/native/tl-registry/src/main.rs#L70) · [#2820](https://github.com/Motoki0705/tennis-lab/issues/2820)
- **304は現行 `status` でも0件**。世代10の3回でREST GETは各9回、合計27回。`status` は通常GETと呼出内キャッシュを使い、`If-None-Match` は明示的に `get_conditional()` を呼んだ場合に送信する。同じ認証の読み取り試験では #2891・#2933 とも `200 → 304` を確認した。前回のコメントにある304が0件という観測を再現し、`status` の呼出経路まで確認できた。ゲートの継続観測には条件付きGETが既にある。 [通常GET `parent/github.py:68`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/parent/github.py#L68) · [条件付きGET `issues/cli.py:420`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/issues/cli.py#L420) · [ゲート `progression_backend.py:79`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/review/progression_backend.py#L79)

### N1 古い `active` 担当

最終発話・ツール記録から48時間以上経過した親は7件。対応するtranscriptが取得範囲にない親は9件で、全9件の親recordも48時間以上更新されていなかった。#1216のrecordは約38日、#1329は約15日更新がなく、GitHubではどちらも閉鎖済み。対象20件にdispatcher管理の印はなく、`active` だけでは自律親の起動枠を消費しない。掲示板の名前保持・未命名親の同期対象には入り得る。表示はHerdrで状態を取得できない親を除外し、配送は現在の担当と経路を再照合する。今回の `status` 計測でlock待ちは0秒だった。 [起動枠 `dispatcher/supervisor.py:137`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/dispatcher/supervisor.py#L137) · [掲示板 `board/service.py:103`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/board/service.py#L103) · [配送 `board/receivers.py:300`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/board/receivers.py#L300)

## 改善案

効果の数値は受入目標の案。

- **再合意・base変更**。`merge_gate_impl.py` と `progression_backend.py` に、親が明示的に再束縛する経路を追加する。新しい実行根拠、現在のHEAD・base・閉鎖対象を照合し、受入範囲やレビュー済み差分が変わった場合は必要な検証から再開する。#2919と旧stacked PRの再現ケースで、権限・baseの変更だけで手動マージへ進む件数を0にする。旧承認の誤継承を防ぐため、controller lockとPR leaseを使って更新する。
- **停止・作成worker・後確認**。`parent/session.py`、`progression_workers.py`、`post_merge.py` で、停止済みself-taskから後継作業への移管と、既存PRへの作成workerの紐付けを記録で照合する。手動マージ済みのPRは、新しい実行根拠でも同じmerge commitで後確認を再開できるようにする。#2896の引継ぎを再利用し、既知ケースの旧lease残留と後確認不足による `release --ended` 拒否を0にする。明示停止・`needs-human` の判定は再束縛時にも検査する。#2875の入力上限修正は適用済み。
- **事前検査**。`review_handoff.py` と `knowledge_progression.py` で、PRと作業対象の関係、base、実行証拠、停止状態を読み取りで一括提示する。#2969で別々に出た2つの拒否を最初の1回で表示する。B5では、正式レビューを予定する作業の開始時に、親の作業対象と閉鎖予定Issueの照合を入れる。旧2例のようなレビュー段階での移行を受入試験で0にする。マージ直前にも最新状態を照合する。
- **CLIの待ちと競合**。`parent/session.py`・`parent/github.py` で既知の証拠Issueへの取得経路を使い、`status` の一覧・タイムライン取得を減らせる条件を計測する。【推】#2891ではこの2要求が計約1.2秒で、9 GETから7 GET、壁時計4.6秒から3秒台半ばが目安。`review-request`・`create-child` は次の実運用で区間別に計測し、公開処理・GitHub・ローカル処理の内訳を確定する。`wait-worker` の `target()` は現行も共有lockなしで索引とrecordを読むため、ここは **#2820** で扱い、並行保存時の誤失敗0件と恒常不整合の検出を検証する。レート制御・待機ポーラーの変更は **#2692**、CI時間の変更は **#2609** と調整する。 [待機側の読取 `worker_wait.py:64`](https://github.com/Motoki0705/tennis-lab/blob/9ad547263/.agents/ops/parent/worker_wait.py#L64) · [#2692](https://github.com/Motoki0705/tennis-lab/issues/2692) · [#2609](https://github.com/Motoki0705/tennis-lab/issues/2609)
- **古い担当の照合**。閉鎖済みIssueと `active` が食い違う13件を、後確認・未公開ログ・引継ぎの有無と合わせて提示する。終了条件を満たした担当の食い違いを13件から0件にする。経過時間だけで担当を解放すると、再開可能なセッションの担当まで失うため、現在のowner・generationと終了根拠の照合が必要。

## 所要が小さかった処理

11-30 12:00以降、実装ゲート16件はGitHubのマージから完了状態の最終更新まで **中央値11秒、最大16秒**だった。`merge-status` も同期間の前景18件で中央値1.3秒。今回の現行世代 `status` 3回ではCPUは約1.1秒で、計測されたlock待ちは0秒だった。

## 再現方法

集計スクリプトと入力は、指定worktreeの `.worktree-outputs/i2891/` に保存した。集計の件数照合とパーサーのスモーク確認は成功した。コード参照はworktreeの `9ad547263`、`status` の実測は稼働世代10の `9a850db47`。

- `collect_github.py` と `scan_progressions.py` は、`cutoff.utc`、GitHubのPR一覧・個別情報・タイムライン、`progression-snapshot.json` を照合する。
- `scan_transcripts.py` と `scan_error_copies.py` は、親に紐付いたtranscriptからツール呼出・結果・エラー文言を抽出する。対象のCodex親transcriptは照合できなかった。
- `scan_registry.py` はregistry、親record、transcriptの最終時刻、GitHub Issue状態を照合する。
- `status-metrics.jsonl` と `status-clock.txt` は、`PARENT_METRICS_FILE` を付けた `tl parent --repo Motoki0705/tennis-lab --parent 2891 status` の3試行。`probe_etag.py` は同じIssueへの通常GETと条件付きGETを比較する。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}