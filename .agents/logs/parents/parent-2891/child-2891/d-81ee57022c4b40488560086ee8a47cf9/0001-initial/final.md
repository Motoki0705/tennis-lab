## 1. 結論

B2 は残存しています。2026-11-29 17:00〜12-01 09:28 JST の観測で、担当範囲の時間を最も消費していたのは次の3点です。

1. **main の更新を受けた判断記録の再生成。** #2838 は PR 作成からマージまで6時間39分、初版を含め15版を要しました。観測期間内の作り直し27回のうち、13回は worker ログだけの追加、5回はログ配下に差分がない更新を受けて発生しました。 [#2838](https://github.com/Motoki0705/tennis-lab/pull/2838)
2. **記録ごとの journal 全体の再検証と書き直し。** #2903 の659件では、他の PR が main を進めない時間帯でも、最初の公開が50分でタイムアウトし、照合の再実行に29分42秒かかりました。約80分のうち54分を、準備・公開待ち・公開済みの3段階の記録更新で観測しました。 [#3020](https://github.com/Motoki0705/tennis-lab/pull/3020)
3. **`release --ended` が公開を同期実行すること。** 期間内に始まった7回のうち4回が、公開未完了を出力してタイムアウトしました。完了した #2753 と #2903 でも、CLI が戻るまで42分18秒と20分43秒かかりました。 [#2922](https://github.com/Motoki0705/tennis-lab/pull/2922) [#3022](https://github.com/Motoki0705/tennis-lab/pull/3022)

## 2. ボトルネックごとの比較

| ID | 状態 | 改善前 | 現在 | 観測期間・データ源 |
|---|---|---|---|---|
| B2 判断記録の再生成 | 残存 | #2838 は前回観測時点で8版、main が44回前進 | #2838 は最終15版。期間内の明示公開12回中、完了時刻を確認できた11回の中央値は30分52秒 | 主期間の CLI transcript・公開 journal・Git。前回値は [#2891](https://github.com/Motoki0705/tennis-lab/issues/2891) |
| B2 release の公開待ち | 残存 | #2708 が再生成中のまま1,061秒以上 | 期間内開始7回中4回がタイムアウト。タイムアウト設定は9分50秒〜28分20秒 | 主期間の transcript と `publication-exits` |
| B2 worker ログによる main 前進 | 残存 | 前回72時間で約33 PR/日。一括化は当時すでに導入済み | 40時間28分で138ターンを64 PRに集約し、74回分の main 更新を削減。実際の公開頻度は約38 PR/日 | Git の first-parent 履歴と GitHub PR |
| N1 journal の記録単位更新 | 新規 | #2891 には公開プロセスの CPU 606秒という観測があり、内訳は欠測 | #3020 の準備12分07秒、`pending` の記録21分27秒、`published` の記録20分24秒 | 12/01 の journal 内時刻と transcript |

## 3. 詳細

### 判断記録の公開と release

明示呼出しは本実行12回、dry-run 5回でした。開始はすべて JST、所要は `分:秒` です。PR の版数には初版を含めています。

| 親 | 明示公開の開始・所要・結果 | PR の最終差分 |
|---|---|---|
| #2708 | 11/29 17:46 `15:01` 打ち切り。18:01 `39:52` 保存 | [#2893](https://github.com/Motoki0705/tennis-lab/pull/2893) 6版、466ファイル、+20,473 / −47行 |
| #2756 | 11/29 18:44 `21:45以上`、終了時刻は欠測。19:29 `55:12`、385件を保存後も311件残存 | [#2838](https://github.com/Motoki0705/tennis-lab/pull/2838) 15版、696ファイル、+31,407 / −1,532行 |
| #2775 | 11/29 18:59 dry-run `2:39`。19:01 `30:52`、`main_advanced`。19:33 `15:30` 保存 | [#2906](https://github.com/Motoki0705/tennis-lab/pull/2906) 5版、297ファイル、+12,639 / −555行 |
| #2711 | 11/29 19:28 dry-run `2:49`。19:31 `35:46`、`main_advanced`。20:07 `34:49` 保存 | [#2910](https://github.com/Motoki0705/tennis-lab/pull/2910) 8版、546ファイル、+13,316 / −2,595行 |
| #2741 | 11/29 20:01 dry-run `3:00`。20:04 `28:21` タイムアウト。20:33 dry-run `3:20` で `readme_refresh_required`。20:36 `20:37`、同じ PR を再照合して保存 | [#2916](https://github.com/Motoki0705/tennis-lab/pull/2916) 3版、887ファイル、+40,668 / −1,573行 |
| #2903 | 12/01 01:31 dry-run を含む呼出し `12:11`。01:43 `50:00` タイムアウト。02:34 `29:42`、`saved_to_main=true` | [#3020](https://github.com/Motoki0705/tennis-lab/pull/3020) 1版、1,052ファイル、+55,545 / −35行 |

- `pending / main_advanced` が戻ったと確認できたのは、期間内開始の明示公開で2回、期間開始前から継続した #2708 の release で1回です。#2708 は62分52秒で戻り、終了 checkpoint に199件が残りました。[#2873](https://github.com/Motoki0705/tennis-lab/pull/2873) は期間開始前から同じ状態で open でした。
- release のタイムアウト4件は #2775 `15:01`、#2711 `15:00`、#2756 `9:51`、#2741 `28:24` です。#2756 の別の呼出しは51秒で終了し、公開未完了とマージ確認不足の両方を出力しました。#2753 は release 内で221件を公開し、終了 checkpoint の残件は0件でした。 [#2922](https://github.com/Motoki0705/tennis-lab/pull/2922)
- #2903 の release は今回の終了処理中に捕捉した10件を #3022 で公開しました。応答に出た「未公開5件」は公開前に作った `remaining_publications` の値です。同じ応答の最終 `publication_exit` は残件0件で、journal でも10件の公開済み記録を照合しました。`session.py:548–552` が担当終了時の status を返し、`log_publication.py:445–481` が公開後の checkpoint を付加する構造です。 [#3022](https://github.com/Motoki0705/tennis-lab/pull/3022) [log_publication.py](https://github.com/Motoki0705/tennis-lab/blob/9ad5472633fac42639649264bdcdc82d627ece02/.agents/ops/parent/log_publication.py#L445)

### 再生成の原因と処理時間

公開イベントは個別ファイルへ追記されます。現在の公開契約では、イベントと後着の worker ログから階層 README、件数、因果リンク、逆参照を生成し、PR の HEAD とマージ後の main で表示の一致を確認します。全体で振る表示ラベルとルート索引があるため、イベントの追加が別ページにも波及します。`publication.py:795–849` はログ配下の差分に関係なく main の SHA を比較し、3回の前進で `main_advanced` を返します。 [navigation.py:126](https://github.com/Motoki0705/tennis-lab/blob/9ad5472633fac42639649264bdcdc82d627ece02/.agents/ops/decision_logs/navigation.py#L126) [publication.py:795](https://github.com/Motoki0705/tennis-lab/blob/9ad5472633fac42639649264bdcdc82d627ece02/.agents/ops/decision_logs/publication.py#L795)

| 読み取り専用の計測 | 実測 |
|---|---|
| 現行の Git スナップショット取得 | 17,273ファイルを `cat-file` 17,273回で取得。壁時計118.7秒、Python CPU 9.4秒、子プロセス CPU 84.9秒 |
| `git cat-file --batch` の試算 | 同じパスとバイト列を3.18秒で取得。全ファイルの SHA-256 一致を確認 |
| Python の README 全体生成 | cProfile の40秒地点で CPU 40.0秒、そのうち `Guard.check` の累積20.9秒。全体の完了時間は計測上限につき欠測。#2903 の親配下996ファイルに絞った生成は2.01秒 |
| #3020 の PR ファイル一覧 | GitHub GET 11ページ、1,052ファイル、11.0秒 |
| #2903 の journal | 公開後の2,676エントリの検証付き読取は cProfile 下で3.35秒。公開前の659件を再現したプレビュー変換は6.19秒 |

`journal.py:344–373` では1件の更新ごとに全体を読み直し、再検証し、ファイルを原子的に書き直します。`publication.py:464–503` がこれを記録ごとに呼びます。#3020 の最初の公開では、最後の `pending` 記録から Git commit まで4分07秒、PR 作成からマージまで2分29秒でした。マージ後のタイムアウト時点では659件が journal 上 `pending` で、照合の再実行中に `published` が記録されました。個々の本番実行の CPU 時間と `regenerating` の累積時間は欠測です。版ごとの commit 時刻と差分は集計に残しました。 [journal.py:344](https://github.com/Motoki0705/tennis-lab/blob/9ad5472633fac42639649264bdcdc82d627ece02/.agents/ops/decision_logs/journal.py#L344) [publication.py:464](https://github.com/Motoki0705/tennis-lab/blob/9ad5472633fac42639649264bdcdc82d627ece02/.agents/ops/decision_logs/publication.py#L464)

### main の前進とログの規模

| 期間 JST | main 更新 | 実装等 | worker 単発 | worker batch | 判断記録 | 共有memory | knowledge 記録 | 直接commit | 更新間隔 p10 / 中央値 / p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 前回の72時間を再集計 | 172 | 47 | 52 | 46 | 10 | 4 | 11 | 2 | 36秒 / 4分41秒 / 58分50秒 |
| 11/29 17:00〜12/01 09:28 | 128 | 27 | 25 | 39 | 8 | 8 | 21 | 0 | 40秒 / 6分36秒 / 52分01秒 |
| うち11/30 12:00以降 | 68 | 16 | 9 | 28 | 2 | 1 | 12 | 0 | 40秒 / 6分36秒 / 54分18秒 |

- 一括化のコードは11/20 10:23にマージされ、最初の batch は同日15:37に3ターンを公開しました。コードマージ前後24時間で、worker ログは17→22 PR、公開ターンは17→43、main 更新は31→37でした。直近の batch 39件は中央値2ターン、最大7ターンです。件数の前後比較には稼働量の変動が含まれます。 [#2292](https://github.com/Motoki0705/tennis-lab/pull/2292) [初回 batch #2318](https://github.com/Motoki0705/tennis-lab/pull/2318)
- #2838 の PR 作成から前回観測の17:00までの44更新、worker ログ26件、更新間隔中央値71秒を再現しました。実際のマージまで範囲を延ばすと68更新、worker ログ36件です。一方、#3020 の初回公開と再照合の区間で main を進めたのは #3020 自身だけでした。 [#2838](https://github.com/Motoki0705/tennis-lab/pull/2838) [#3020](https://github.com/Motoki0705/tennis-lab/pull/3020)
- `.agents/logs/parents/` の Git 上の規模は、11/27末 **11,765ファイル・39.1 MB**、11/28末 **12,678・42.5 MB**、11/29末 **15,902・54.3 MB**、11/30末 **16,142・55.1 MB**、12/01 09:28 **17,273・59.1 MB**。11/29 17:00 の固定 main は13,514ファイル、45.4 MB、README 3,570枚でした。観測期間にファイル数が28%、サイズが30%増え、現行のスナップショットは増えたファイルごとに Git を1回起動します。

## 4. 改善案

1. **最初に journal の一括更新と Git の一括読取を入れる。** `decision_logs/journal.py` と `publication.py` で、固定した記録群を一度検証し、準備・`pending`・`published` の各段階を一括で確定する。659件の記録更新を54分から5分以内、同一ツリーの取得を119秒から5秒以内とする受入目標を置けます。一括更新は、途中停止後の再開、記録の重複、担当世代交代を検証する必要があります。#2903 の Rust 化は registry が対象で、この計測は判断記録の journal です。 [#2903](https://github.com/Motoki0705/tennis-lab/issues/2903)
2. **ログ subtree が同じ main 更新では版を作り直さない。** `publication.py` の最新 main 検査でログ subtree の Git オブジェクトを比較します。今回の27回中5回が直接の削減対象です。次に `navigation.py` の表示ラベル、親別ページ、ルート索引の依存を整理し、変更した入力から再生成範囲を確定できるようにします。対象外のページまで含め、全生成とのバイト一致を受入条件にします。
3. **再生成を速くしても競合が残る場合は、イベントの確定と閲覧用 README の更新を別の時点にする。** main 上でイベントを追記し、README は固定したイベント版から生成する方式なら、既存イベントを変更せずに出版時の共有 README 競合を減らせます。専用ブランチは main の前進から公開を独立させられますが、同じブランチ内のルート索引の競合には対応が要ります。別リポジトリは権限・保持・リンクの移行範囲が広がります。main のマージキューで生成結果を直列化する案は、全更新経路との調整が必要で、全体生成の CPU コストも残ります。まず同じリポジトリで追記イベントと閲覧生成を切り離す案を推奨します。
4. **release は永続化した公開残件を返し、公開の完了は既存の明示再開経路で照合する。** `parent/log_publication.py` と `worker_logs/lifecycle.py` で、終了確定から checkpoint の応答までを30秒以内とする目標を置きます。公開前・公開後の残件が同じ応答で食い違わないよう、最終 checkpoint を終了時の残件表示に使います。終了後に処理が中断した場合も、固定済みの記録と担当世代から回収できることが条件です。
5. **worker ログは既存の節目で、同じ親の複数の委任をまとめる。** 現在は同じ委任内、最大32ターンです。実際のマージ時刻を30分枠に入れ、同じ親のターンを最大32件でまとめる試算では、64→40 PR、全 main 更新128→104回でした。【推】30分を公開遅延の検証目標とし、明示公開では即時に処理する運用が候補です。実際に準備がそろった時刻はこの試算に含まれず、複数委任の固定 manifest と世代照合の検証が必要です。 [worker_logs の公開契約](https://github.com/Motoki0705/tennis-lab/blob/9ad5472633fac42639649264bdcdc82d627ece02/.agents/ops/worker_logs/README.md#専用prと限定merge例外)

#2609 は CPU CI、#2692 は GitHub API 消費制御、#2820 は `wait-worker` の registry 読取が対象です。マージ済みの #2895 と #2896 は、B1 のマージ後確認と B3 の修正・手動マージ回復を扱います。 [#2609](https://github.com/Motoki0705/tennis-lab/issues/2609) [#2692](https://github.com/Motoki0705/tennis-lab/issues/2692) [#2820](https://github.com/Motoki0705/tennis-lab/issues/2820) [#2895](https://github.com/Motoki0705/tennis-lab/pull/2895) [#2896](https://github.com/Motoki0705/tennis-lab/pull/2896)

## 5. ボトルネックではなかったもの

- **ログ専用 PR による Actions の起動。** 単発 worker 25件、batch 39件、判断記録8件の計72件で、PR と main push の CI・Knowledge library はいずれも起動0件でした。main の更新回数への寄与は72回です。 [CI の `paths-ignore`](https://github.com/Motoki0705/tennis-lab/blob/9ad5472633fac42639649264bdcdc82d627ece02/.github/workflows/ci.yml#L3) [Knowledge library の対象パス](https://github.com/Motoki0705/tennis-lab/blob/9ad5472633fac42639649264bdcdc82d627ece02/.github/workflows/knowledge.yml#L1)
- **#3020 の PR ファイル一覧取得と PR の公開時間。** 一覧取得の再計測は11秒、PR の作成からマージは2分29秒でした。約80分の公開・照合の中で実測した大きな区間は journal 更新の54分です。 [#3020](https://github.com/Motoki0705/tennis-lab/pull/3020)

## 6. 再現方法

指定 worktree の `.worktree-outputs/i2891/` に集計を置きました。`main` は観測終了時点の `9ad547263` に固定しています。

- `collect_public.sh` と `measure_main.py` は GitHub の GET 結果、PR メタデータ、固定した Git 履歴を入力に、`main-summary.json` を生成します。
- `measure_publications.py` と `scan_transcripts.py` は親の公開 journal、終了 checkpoint、Claude・Codex の transcript を入力に、`state-summary.json` と `transcript-summary.json` を生成します。バックグラウンド呼出しの所要は終了通知までの壁時計です。`publication-recovery` に期間内の記録はありませんでした。
- `profile_publication.py` は `PYTHONPATH=.agents/ops` で実行し、読取・生成・GET の計測結果を `profile-*.json` に保存します。Git と GitHub の突合、ログイベント増分2,290件の一致、Git 読取方式間の内容ハッシュ一致を確認しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}