# 明治 V6 の新旧方式で球・接触の誤差伝播を比較する

[#3449](https://github.com/Motoki0705/tennis-lab/issues/3449) の比較は、同じ劣化済みの球・詳細接触・選手観測を C15 と C18/C19 に渡す。C15 は S3 のロスターを使い、全試合 DP は C16 の手首から得る候補も使う。両方式の点・試行・候補は C21 の統計定義で集計する。 [事前計画](plan.md)

開発の推論でも全69本の観測を同じ条件で編集する。C22の開発では58本だけを再生した。C23では、全試合DPに同じ時系列を与え、観測を伏せた枠によるC15の停止を避けるため、C18〜C20と同じ観測の使い方を採る。水準の選定にはtrain・valの採点だけを使い、凍結後に保存済みの出力をtestで採点する。

## 測定前の照合

隔離したPostgreSQL 17のDBで、元のC15コードの観測のみの出力、保存済みのC18の事実投影、C21の固定セルを照合する。照合にはC16の固定 `match-default.json`、C21の `audit/c18-observed-facts.json` と `meiji/statistics.json` を使う。入力のハッシュは [C21の実行証拠](../run-i3392-match-sequence-analytics/receipts.json) に従う。

```bash
bash knowledge/runs/run-i3449-sequence-error-propagation/parity.sh \
  "$C23_OVERLAY" "$MEIJI_ROOT" "$C16_PLAYER" "$C21_REVIEW" "$OUT" "$POSTGRES_PROJECT"
```

`C23_OVERLAY` は共有venv外に置いた `uv.lock` 固定版のPython依存。 `POSTGRES_PROJECT` は新規の専用Composeプロジェクト、 `OUT` は新規出力ディレクトリを指定する。 `parity.json` に実行版、照合ハッシュ、DPの時間とRSS、DBの容量と空きを記録する。

初回ジョブ `20261203T170634Z_3bb73623a708_c23-unedited-control-parity` は終了値2。起動スクリプトが余分な `+` 4個を渡し、引数解析で停止した。照合は0件で、専用DBの公開スキーマにはテーブルがなかった。引数をBash配列で渡す形に修正し、空白を含むパスも含めた実際の引数列を回帰テストで確認した。

親が承認した1回の再投入は `20261203T174157Z_b486980d0da7_c23-unedited-control-parity`。修正 `7f09d5155` を使い、初回と同じ固定入力、専用DB、照合条件、予算で登録した。

再投入の終了値は1、ジョブは395.146秒。C15の固定出力と再現出力は SHA-256 が一致し、点候補は74件、最初の停止は `clip_011`。C18のSQL監査は69点・93試行・364本の支持された遷移を含めて差分0件。DPは19.910壁時計秒、ピークRSS 1,436,516 KiB。 `outputs/c23/control-parity/parity.json` と `c18-sql-audit.json` に結果を保存した。

停止理由は、比較器がレポート直下の `generation` に正規化を適用しなかったこと。保存済みのC21出力は1,646セルと根拠が一致した。読み取り専用でDBを取得し、統計の指紋に入る `match_sequence_runs.source_head` だけをメモリ上で固定C21の実行HEAD `9537a2bd305de33c376a87856226ca3510cadcfc` に置き換えたところ、固定世代 `b839a37a77bd74db265e72ed153c3a6a35cd08e759c34e0cddc41286639beb27` と一致した。実行HEAD `7f09d51558710a8ffc56df604c711584f2bb2cd0` の世代は `ba7abf267cfb84176ad5d2f8074913b28d29a664f6419870b8be634a919fc3f3`。この時点のDBは23,811,763 B、C21の1スコープだった。実測ジョブの元の失敗記録を保存し、C15の実験スコープのDB照合は親の判断を待つ。

### 保存済み対照からの継続

親は、保存済みのC15・C18・C21の証拠を採用し、未実行のC15実験スコープのDB照合から続けることを承認した。保存出力からC15の点・試行・得点辺を復元する。プロセスはC15のDB格納と統計生成を行い、読み戻したセルと根拠を生成時の出力と照合する。比較から外れるフィールドは `generation`・`created_at`・`updated_at` のみ。再開の受入記録は `resume-c15.json`。

```bash
bash knowledge/runs/run-i3449-sequence-error-propagation/parity.sh \
  "$C23_OVERLAY" "$MEIJI_ROOT" "$C16_PLAYER" "$C21_REVIEW" "$OUT" "$POSTGRES_PROJECT" \
  --resume-c15 --saved-controls "$SAVED_CONTROLS" --prior-wall-seconds "$SPENT_WALL_SECONDS"
```

`POSTGRES_PROJECT` は既存のC21照合DBを指し、`OUT` は再開結果の新規ディレクトリ。今回の既消費枠は416秒。先行ジョブ2件の資源枠取得後の経過396.578秒と、読み取り専用の世代監査2回の実時間を合算して切り上げた。

継続ジョブ `20261203T180235Z_ceee91b2dbed_c23-c15-database-parity` は終了値1、所要8.449秒。投入時に誤って渡したSHA-256は `88f4d7e4dc3bc749604d191dc820ccd06ed64bb661a022ab22d36dc75adb59c99` で、C18 SQL監査の値と取り違えていた。保存済み `parity.json` の正しいSHA-256は `88f4f3be1a6b873ac9061311d5620cab200d8beca41507b81643e23900ccb189`。C15の計算・書き込みに入る前の検査で止まり、既存DBにはC21の照合スコープ1件だけが残った。失敗記録は `outputs/c23/control-parity-c15/resume-c15.json` に保存した。

転記箇所を減らすため、親が採用した照合記録のSHA-256を再開コードで固定した。回帰テストでは、記録を読めることと、C18のSQL監査を照合記録の位置に置いた場合に拒否することを確認する。再投入の既消費枠は425秒。

起動時の引数エラーに対して承認された1回の再投入は `20261203T180721Z_b63d32f06fd5_c23-c15-database-parity-retry`。投入前に、ジョブが使う同じ関数で承認済みの `parity.json` のSHA-256を確認した。このジョブの出力先は `outputs/c23/control-parity-c15-retry`。

### C15スコープの統計生成での停止

再投入は終了値1、所要134.678秒。実行HEAD `4587348a3c7a4f340b9e72006c747ddefa795a38` でC21の1,646セルと世代の照合を通過し、C15の実験スコープ2に74候補と88得点辺を格納した。S2打者・S4幾何・S3帰属の出力も保存した。C15投影が候補窓の `source_event_ids` を出していなかったため、C21集計器が接触を候補に結び付ける段階で停止した。C15の統計スナップショットは0件、専用DBは29,972,147 Bだった。

C15投影は候補窓内の観測イベントIDを保持し、DB格納はこの項目を欠く投影を事前に拒否する。隔離したPostgreSQLの回帰テストで、窓内の保留接触は統計と根拠表示に残り、窓外の接触には候補の保留が付かないことを確認した。読み取り専用の監査で保存済み74候補の窓と620件の参照を照合した。修正後の投影から候補窓の新フィールドを除くと、保存済み投影のSHA-256 `8353b690d356e2d1ee69b34cb14f9188d1d0a538fe12f90f0f5ef26534615950` と一致する。修正後の投影のSHA-256は `998cfc46f9a066d7c340df6a75a94892141503fafef5901463625c2989e90677`。測定用DBと失敗記録は保存し、C15の統計生成の再開条件は親の判断に戻す。

### 新しい専用DBでの照合

スコープ単位の削除経路がないため、親の判断に従って新しい専用DBにC21の照合スコープを作る。C15は保存済みの局所結果のハッシュ、74候補、最初の停止 `clip_011` を照合し、修正後の投影を新DBへ格納する。C15の統計セルと根拠は、同じ比較器で生成時とDB読戻しを照合する。失敗したスコープ2のDBと `outputs/c23/control-parity-c15-retry/` は失敗時の証拠として保存する。

起動の回帰は、既存の `test_sequence_control_launcher_passes_only_parser_arguments` に再作成の1ケースを加えて検査する。Dockerとタイムアウトを代替し、新DBの起動と残り時間が実際の引数列に反映されることを確かめる。約1秒以内を見込み、既存の保存結果のハッシュ検査と、窓内の保留接触から統計と根拠を読み戻すPostgreSQLテストも実行する。固定出力、両世代の指紋とC15投影の最終照合は専用DBのジョブで行う。

```bash
timeout "$((21600 - SPENT_WALL_SECONDS))" \
  bash knowledge/runs/run-i3449-sequence-error-propagation/parity.sh \
  "$C23_OVERLAY" "$MEIJI_ROOT" "$C16_PLAYER" "$C21_REVIEW" "$OUT" "$POSTGRES_PROJECT" \
  --rebuild-c15 "$SAVED_CONTROLS" "$SPENT_WALL_SECONDS"
```

`SAVED_CONTROLS` は承認済みの `outputs/c23/control-parity/`。既消費枠は581秒。起動失敗と統計生成での停止を含む先行ジョブの資源枠取得後の時間および読み取り専用監査を合算し、秒単位で切り上げた。新しい出力先は `outputs/c23/control-parity-rebuilt/`、専用DBは `tennis-c23-3449-rebuilt`。PostgreSQLを使った回帰と起動・照合器の計16件が通過した（pytest 9.02秒）。

候補窓の接触参照が欠けた停止に対する作り直しを、`20261203T182708Z_04db103ed2ca_c23-rebuild-control-parity` として投入した。投入時のコードHEADは `06cf6afc4aa018f0d5ea90584bb928667d7cbb56`。照合結果と実行時のHEADは新しい出力先の `parity.json` に記録する。

終了値は0、資源枠取得後の壁時計は354.799秒。実行HEADは `06cf6afc4aa018f0d5ea90584bb928667d7cbb56`。C18のSQL監査は69本・93試行・364遷移で差分0。C21は1,646セルと根拠が一致した。実行世代 `a19863a1eaa021cf08d8a040180480e9aab9c6bd4ed09f51305df02266519699` の `source_head` をメモリ上で固定C21のHEADに置き換えると、固定の世代 `b839a37a77bd74db265e72ed153c3a6a35cd08e759c34e0cddc41286639beb27` を再現した。C15の74候補と最初の停止 `video_000/clip_011` が一致し、投影SHA-256 `998cfc46f9a066d7c340df6a75a94892141503fafef5901463625c2989e90677` をDBから再現した。生成した1,654セルは根拠も含めてDBの読戻しと一致した。DPは18.259秒、ピークRSSは1,434,156 KiB。終点の新DBは31,332,019 B、WALは50,331,648 B、DBボリュームの空きは258,962,534,400 B。ここまでの計上時間は935.799秒。 [照合結果](control-parity.json)

## 劣化入力と再生の検証

入力編集のテストは、小さな観測でC22と同じseedが同じ編集を生むことと、統計まで渡す観測の内容ハッシュを検査する。E軸では同じ粗分類の異なるsubtypeを使い、移動・削除・保留を元イベントのIDで区別する。C21のDB回帰では複数のイベントを持つ既存のfixtureを使い、保存した接触の論理キー、所属、劣化のpinを確認する。回帰は合成入力で行い、実データの照合と資源計測は親CLIのローカルジョブに分ける。測定では、固定の入力を一度検証して読み込み、各条件で新しい球・接触の観測を作り、共通の入力をC15とDPに渡す。

専用DBの再構築で使ったコマンドはS2、S3、S4ごとに固定ファイルを読み込む。同じ所要時間で78条件を繰り返すと約7.7時間になる。測定用の経路は、固定ファイルを初回に読み込み、C21の同じ統計生成器と各段階の書込み処理に編集済みの球・接触を渡す。未編集の両方式のセルと根拠が固定出力と一致することを、この経路で照合する。あわせて評価参照の読込みを拒否した状態でE対照の詳細ラベルとC16候補を構成し、測定前の時間と容量を記録する。

合成入力とPostgreSQLの回帰34件が通過した（pytest 9.50秒）。追加4件はE4の元ラベルと保留、B5のクリップ別乱数、78条件の構成、test参照のオープン時の拒否を検査した。既存のPostgreSQL回帰に、移動済み接触と元の時刻の照合を追加した。

```bash
timeout "$((21600 - SPENT_WALL_SECONDS))" \
  bash knowledge/runs/run-i3449-sequence-error-propagation/replay.sh preflight \
  "$C23_OVERLAY" "$POSTGRES_PROJECT" --meiji "$MEIJI_ROOT" --players "$C16_PLAYER" \
  --fixed-statistics "$C21_REVIEW/meiji/statistics.json" \
  --fixed-c15-statistics "$C15_CONTROL/c15-statistics.json" --output "$OUT" \
  --prior-wall-seconds "$SPENT_WALL_SECONDS" --retained-db-bytes "$RETAINED_DB_BYTES"
```

測定用経路の照合を `20261203T185323Z_5b2ca6e58e79_c23-replay-preflight` として投入した。投入時のコードHEADは `f015c8e2694d28dad9dbcc790389c69e1b873c0a`。既消費枠936秒と保存済み2 DBの61,304,166 Bを計上し、専用DB `tennis-c23-3449-preflight` と `outputs/c23/preflight-replay/` を割り当てた。新しい出力先の `replay.json` に照合結果と所要時間を記録する。

終了値は1、壁時計は23.437秒。C16の窓を全クリップ分保持する際、読み込み済みのNumPyメモリマップがファイル記述子を保持し、`EMFILE` で停止した。失敗時の `replay.json` のSHA-256は `17bf415627117232d727af34549ade6298e6a9d110f1221a6cdadb6519dfa30b`。このDBの読み取り専用確認では、系列、接触、統計スナップショットは各0件、容量は10,385,075 Bだった。

回帰では、同じローダーに小さな実ファイルをメモリマップした観測窓を複数渡し、保持した窓の配列の値と型、および元マップが解放されたことを確かめる。測定用の窓を保持する箇所でファイルを参照する配列を切り離す。

C16のボール座標・有効性・選手ID・身体配置マスクを、窓ごとに配列へコピーするよう修正した。12窓の回帰は修正前に失敗し、修正後は読み込み中に保持する元マップが1窓分以下になり、完了時に全て解放された。関連する合成入力・PostgreSQLの回帰は35件通過（pytest 9.23秒）。入力・条件・資源上限を保った事前照合を新しい専用DBで1回再投入する。既消費時間は960秒、保全する3 DBの合計は71,689,241 Bとして計上する。

再投入は `20261203T190055Z_5c81ae99fc3d_c23-replay-preflight-retry`。投入時のコードHEADは `76d676da3117c7adff7cd191f5766d88c502871a`、専用DBは `tennis-c23-3449-preflight-retry`、出力先は `outputs/c23/preflight-replay-retry/`。初回の照合DBと出力は保全した。

終了値は0、資源枠取得後の壁時計は170.984秒。測定用の経路でも、C15の投影と1,654セル、C21の投影と1,646セルおよび根拠が固定出力と一致した。両方式が受け取った観測内容のSHA-256は `1eb234b58bacce1bf118a7af2d93b745162d3298bac662b379946d52fda7abbe` で一致した。DPは18.649秒、ピークRSSは1,546,936 KiB。E対照の準備では616仮説のうち573件を採用し、C22の全69本での確認と件数が一致した。 [照合ジョブの記録](replay-preflight.json) · [B対照の照合項目](replay-preflight-control.json)

準備に108.490秒、B対照1組の再生と格納・照合に48.928秒かかった。この実測を使った開発78条件の累積壁時計の見積もりは5,044.749秒、確認済みのDBを含む容量の見積もりは1,930,998,143 B。実際の劣化条件での処理時間と分割採点は別に計る。この段階までの起動を含む計上時間は1,130.984秒。

## 開発再生

全69本の観測を入力とし、採点用参照のファイルオープンを拒否するプロセスで78条件を再生する。各条件を1回生成して新旧に渡し、DBに156スコープを保存する。既消費の壁時計は秒単位で切り上げて1,131秒、保全済み4 DBは102,791,884 Bとして計上する。

```bash
timeout "$((21600 - SPENT_WALL_SECONDS))" \
  bash knowledge/runs/run-i3449-sequence-error-propagation/replay.sh development \
  "$C23_OVERLAY" "$POSTGRES_PROJECT" --meiji "$MEIJI_ROOT" --players "$C16_PLAYER" \
  --output "$OUT" --prior-wall-seconds "$SPENT_WALL_SECONDS" \
  --retained-db-bytes "$RETAINED_DB_BYTES"
```

開発再生は `20261203T190740Z_57b95026317e_c23-development-replay` として投入した。投入時のコードHEADは `b82aad0c9acde476c09407442d994cee51b37e05`、専用DBは `tennis-c23-3449-development`、出力先は `outputs/c23/development/`。終了時の `replay.json`、条件別の編集台帳と出力のSHA-256を確認してから、train・valの採点に進む。

### 最後の条件での停止

開発再生は終了値1、資源枠取得後の壁時計3,676.107秒。最後の `E4-5-s44` で、DP開始から0.265秒、8辺・8状態の時点にプロセスの最大RSSが3,519,316 KiBとなり、上限3,145,728 KiBで停止した。この条件は編集台帳とDPの計時記録まで保存した。両方式の投影・統計の格納は0件だった。 [実行台帳](development-stopped-replay.json) · [停止条件の記録](development-stopped-condition.json)

完了済みの77条件は、両方式に渡した観測ハッシュ、各条件の編集台帳のハッシュ、予測と統計の出力ハッシュ、DB上の154スコープ・249,612セルの世代と対応を読み取り専用で確認した。E対照は各seedの616件について、C22の全69本での支持フレーム、保留理由、根拠ハッシュと一致した。完了したDPの最長は `B5-0.001-s43` の25.107秒。開発DBは1,711,797,939 B、WALは452,984,832 B、保全済みDBを含む容量は1,814,589,823 Bだった。ここまでの累積壁時計は、起動を含め4,807.107秒。 [読取り監査](development-stopped-audit.json)

`ru_maxrss` はプロセスの起動以来の最大値を返す。開発再生の同じプロセスでは、最初のDP終了時の1,537,240 KiB（約1.5 GiB）から、停止時の3,519,316 KiB（約3.4 GiB）まで増えた。完了済み77条件のDP終了時は、いずれもプロセス全体の値が3 GiBを下回った。直前の `E4-5-s43` のDP終了時は2,354,348 KiBで、その後の増加区間は記録から特定できない。長時間の連続再生に備えた原因調査は今後の課題とする。凍結後のtestには保存済みの再生出力を使う。

### 最後の条件の再実行

親の承認に従い、保存済み77条件を採用し、残る `E4-5-s44` だけを独立プロセスと新しい専用DBで1回実行する。停止時の編集台帳・観測内容・C16候補のハッシュを揃えてから厳密DPを開始する。DP開始直前に `VmHWM` の計測を区切り、開始前のプロセス全体の最大RSSも保持して3 GiBの上限を検査する。 [Linuxの`/proc`仕様](https://docs.kernel.org/filesystems/proc.html)

停止記録と再生成した入力を照合するテストは、編集台帳、観測、C16候補の異なる値を拒否することを合成入力で確かめる。RSSのテストは独立した短時間プロセスを使い、計測区間を区切っても区間開始前の最大値が予算の判定に残ることを確認する。開発採点に入る前に、2 DBから78条件・156スコープが欠けや重複なく揃うことを照合する。

実行記録を読んで選択される条件が `E4-5-s44` の1件であることを確認した。新規6件を含む関連テスト41件が通過した（pytest 10.24秒）。開発再生と停止後の読み取り監査を合算して既消費を4,818秒、保全済みDBの容量を1,814,589,823 Bとした。

```bash
timeout "$((21600 - SPENT_WALL_SECONDS))" \
  bash knowledge/runs/run-i3449-sequence-error-propagation/replay.sh recover \
  "$C23_OVERLAY" "$POSTGRES_PROJECT" --meiji "$MEIJI_ROOT" --players "$C16_PLAYER" \
  --stopped-output "$STOPPED_DEVELOPMENT" --output "$OUT" \
  --prior-wall-seconds "$SPENT_WALL_SECONDS" --retained-db-bytes "$RETAINED_DB_BYTES"
```

再実行は `20261203T202217Z_5234c66bcc46_c23-recover-e4-5-s44` として投入した。投入時のコードHEADは `d28d422497f51b1c0289500759b0a1826465d392`、専用DBは `tennis-c23-3449-development-e4`、出力先は `outputs/c23/development-e4-recovery/`。元の開発DBと出力は保全した。

終了値は0、起動を含む壁時計は181.025秒。停止時に保存した編集台帳、観測、C16候補の4つのSHA-256と一致した。厳密DPは6.097秒で73番層（0始まり）まで進み、379,344辺・4,208状態だった。DP区間のピークRSSは1,280,644 KiB、DP開始前までの最大RSSは1,048,760 KiB。保存した各方式のスコープに1,298セルがある。DBは保存直後に91,567,795 B、WALは100,663,296 Bだった。 [実行台帳](development-recovery.json) · [条件と計測値](development-recovery-condition.json)

採点前の読み取り監査で、元のDBの77条件・154スコープと再実行DBの1条件・2スコープを照合した。78条件について、各方式がちょうど1回ずつ揃い、観測と編集台帳のハッシュ、予測と統計のファイルハッシュ、DBの方式、統計の世代と252,208セルの件数が一致した。監査のJSONは `outputs/c23/development-inventory.json`、SHA-256は `7dc382554201fec16e9f5b746f1e2b7d0e6f2b6b463f45a3758b3d3044617316`。採点ジョブの入口でもこの照合を行う。

### 開発採点

C14の独立参照は固定V6と照合済みのC22の参照DBから読む。SQLでtrain 47本とval 11本に絞り、評価参照の元ファイルを開こうとするとジョブを停止する。勝者エンドはC14の勝者エンド、チームとスコアは得点台帳、終了原因はC22と同じ確度・来歴の条件を使う。各クリップの参照点は開始サーブ、未記録なら終了の時刻で照合し、その時刻を支持窓に含む点投影が一つのときに採点する。個別splitに加え、trainとvalの和集合を独立に集計する。

採点用のsplit集計は、方式名が明示された実験スコープでC21の統計を使う。保存済みの全試合の得点状態から機会を求め、ゲーム率は全支持点がその集計範囲にあるゲームを使う。点が属するゲームの参加者を確定できない場合は理由を保持する。着地深さの相対coverageは元の詳細接触IDを対応づけて測る。E軸の編集数と、編集後に観測の支持を得た接触の数をそれぞれ記録する。

実データの再実行分で、両方式の保存投影から開発3集計まで読み取れることを確かめた。回帰35件が通過した（pytest 11.15秒、PostgreSQLを含む）。追加6件は、勝者エンドとチームの適用条件、点の対応、開発参照のSQL、seedをまたぐ水準選択、E4の支持、splitにまたがるゲームの除外と帰属保留を検査した。既存のPostgreSQL回帰で、1クリップの比較スコープから同じセルが得られることも確かめた。

開発採点へ引き継ぐ累積壁時計は、再実行と採点前の読み取り確認を含め5,040秒とした。起動時に残りの上限をタイムアウトへ設定し、各条件の後にDBの容量、空き、WALと所要を記録する。

開発採点 `20261203T204607Z_8559f18bc23d_c23-development-assessment` は、HEAD `2dc03609dc03331b5a1bb721e44e6bfa07155e55` で終了値0、起動込み1,294.961秒だった。78条件・156スコープを採点し、個別条件と水準選定を `outputs/c23/development-assessment/` に保存した。最大のDB合計は1,906,321,458 B、ここまでの累積壁時計は6,334.961秒だった。

開発合算58本のB対照で、勝者エンドの確定は全試合DPが38件、C15が29件で、両方式とも確定した値は全件正しかった。E対照ではDPが29件、C15が22件だった。A/Bの勝者チームは両対照で確定0件だった。B対照の確定を1件失うと相対coverageはDPで2.63ポイント、C15で3.45ポイント下がる。E対照ではそれぞれ3.45と4.55ポイント下がる。

### 水準の凍結とtest採点

保存した開発82ファイルを照合した。全基準でB1はDPが4水準を通過し、C15は最弱の1 pxが通過、2 pxが最初の未達だった。B2はDPが全水準を通過し、C15は0.005が最後の通過、0.01が最初の未達だった。両方式が選んだ水準の和集合はB1の4水準と他の5軸の各2水準になった。3 seedと対照6条件を合わせて48条件を凍結し、両方式で確認する。E2は、偽の接触に観測から詳細subtypeを付けられないため適用不能とした。 [凍結ファイル](freeze.json)

test採点の入口で、凍結コミット、条件順、両DBの保存済み入出力のハッシュ、開発結果のハッシュ、実行環境と残りの予算を検査する。C14の得点台帳・勝者・終了原因・開始サーブを、test 11本に限定した1クエリで読む。同じSQLで読んだ開発58本のSHA-256が開発採点時の `5b104b3d3a9580e21f313b5b4d3523a82cd7299f7d316e9f528f75a293907710` と一致することを確認した。test参照の読込み直前に排他的な記録を作成し、同じ観測アーカイブへの二度目の起動を拒否する。推論を再生せず、保存済み出力からtestの指標を集計する。

凍結前の回帰はPostgreSQLを含む29件が通過した（pytest 10.92秒）。参照をsplitごとに1クエリで読むこと、選定条件を重複できないこと、test参照の二度目の読込みを拒否すること、DB版・編集台帳の変化で固定値が変わることを確認した。

test採点 `20261203T211721Z_6ef5558f4451_c23-test-assessment` は凍結コミット `715a0d41412711af3369e7b9aad23e525115b579` で終了値0、起動込み199.073秒だった。11本を1バッチで読み、48条件・96スコープを採点した。推論の再生は0回。凍結・参照の記録と48条件のSHA-256を照合した。開始時の累積壁時計は6,375秒、終了時は6,574.073秒。実験用DBの最大合計は1,906,321,458 Bだった。 [test実行記録](test-confirmation.json) · [参照の読込み記録](test-reference-receipt.json)

testでは、B1・B2・B4で確認した水準が両方式ともすべて通過した。B5・E1・E4は最弱の確認水準から両方式とも未達だった。B対照の勝者エンドはDPで8/11件、C15で7/11件を確定し、E対照ではDPで6/11件、C15で4/11件を確定した。対照も含めて、採点できた勝者エンドと得点後スコアの誤確定は0件だった。勝者チームの対照確定は0件でN。testのスコアはC15で確定0件、DPの確定は各条件で最大1件だった。

[比較図、方式別の限界、判定表と編集台帳](results.md)

## レビューで見つかった実装の誤りの訂正による再集計（事前計画からの逸脱）

正式レビューの対象は [PR #3461](https://github.com/Motoki0705/tennis-lab/pull/3461) の `7c503c2ed7b63f21885639d65a926762375ff70d` と [記録 PR #3462](https://github.com/Motoki0705/tennis-lab/pull/3462) の `9d86aead7c36f20258a8c6f0efcf6a559ac94139`。上の節、[凍結ファイル](freeze.json)、[当初の結果](results.md) は、事前計画の手順で得た記録である。

測定後の監査では、2つの再生DBを読み取り専用で開き、採点に使う行から各スコープの世代指紋を計算する。C15の候補窓は、保存した採用済み観測から接触IDの集合を組み立てて照合する。旧版で収録セルと基準の値を再現してから、得点を支持する辺のクリップでゲームの所属を決める新版でセルを再集計する。各集計でセルの値、分母、保留理由と判定を照合する。点の独立参照に基づく判定には、保存済みの採点を使う。

当時の開発採点の境界はSQLのsplit条件だった。測定後に、train・valだけを公開するPostgreSQLのビューと専用ログインを追加した。読み取り接続で元の参照表のSELECTが拒否されることを確認する。当時の実行HEADのSQLをこの接続で再現し、47本と11本の参照ハッシュを当時の記録と照合する。当時のジョブログにはSQLトレースがなく、実行HEAD、SQLのsplit条件、採点時に保存した参照ハッシュを証拠とする。

`C23_ARCHIVE` に元の `outputs/c23`、`C14_REFERENCE` に当時の `--reference-archive`、`DEVELOPMENT_JOB` に当時のローカルジョブの記録ディレクトリを指定する。新しい出力先 `OUT` と、当初の測定と事前照合に使った壁時計 `SPENT_WALL_SECONDS` を指定する。

```bash
export PYTHONPATH="$PWD:$C23_OVERLAY:$PWD/knowledge/runs/run-meiji-v6-error-propagation:$PWD/knowledge/runs/run-meiji-v6-error-propagation-pilot"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -B -u knowledge/runs/run-i3449-sequence-error-propagation/review_audit.py \
  --archive "$C23_ARCHIVE" --reference-archive "$C14_REFERENCE" \
  --development-job "$DEVELOPMENT_JOB" --output "$OUT" \
  --prior-wall-seconds "$SPENT_WALL_SECONDS"
```

監査は、開発で読み込んだSQLとハッシュ、スコープごとの世代指紋、セル・分母・保留理由・判定の差分を出力する。判定か開発の選択水準に差があれば、差分一覧を保存して親の判断を待つ。

### 監査結果

ジョブ `20261203T222132Z_691a92607596_c23-review-archive-audit` は、実行HEAD `6e8d0ac5e19768d00f641743d8ca3895809e466a` で終了値0、起動込み2,819.578秒だった。照合の枠を含む起動前の計上6,695秒を足し、累積は9,514.578秒となった。保存済みの2 DBを利用し、測定で作ったDBの最大合計は1,906,321,458 Bだった。test参照の読込みは0バッチ、推論の再生は0回。 [監査の集計と出力のSHA-256](review-audit/summary.json)

- **候補窓の接触参照**。開発78スコープの5,718窓で、保存IDと観測から求めたIDの差は0件だった。そのうち確認に使った48スコープは3,529窓だった。 [スコープ別監査](review-audit/scope-audit.jsonl)
- **ゲーム率の帰属保留**。開発の727,240セルと確認の145,082セルを照合した。差が出たのは全試合DPの12条件で、サービスゲーム取得率とリターンゲーム取得率の各60セルだった。trainが24セル、開発合算が96セルで、valとtestは0セル。候補数と保留数が増え、追加の保留理由は `game_boundaries_unresolved` と `pair_participation_unknown` だった。120セルの確定分母は訂正前後とも0。適用基準の値、P・F・U・Nの判定、開発で選んだ水準の変更は0件だった。 [変更セルの値・分母・保留理由](review-audit/changed-cells.csv) · [判定と水準選択の差分](review-audit/changed-decisions.json)
- **開発の参照隔離**。開発採点ジョブ `20261203T204607Z_8559f18bc23d_c23-development-assessment` の実行HEAD `2dc03609dc03331b5a1bb721e44e6bfa07155e55` から6文を再現した。参照行を返した4文はtrain・valに限定され、58本の参照のSHA-256は当時の値 `5b104b3d3a9580e21f313b5b4d3523a82cd7299f7d316e9f528f75a293907710` と一致した。測定後に作成した開発用接続で同じハッシュを得た。元の参照表からtest行を選択するSQLは `42501` で拒否された。 [実行SQLとハッシュ](review-audit/development-reference-audit.json)
- **採点データの指紋**。開発の156スコープは、開発DBの154件と再実行用DBの2件。再計算した156個の指紋は凍結時の値と一致した。このうち確認に用いた96スコープも全件一致した。 [スコープ別の世代指紋](review-audit/scope-audit.jsonl)

変更セルの完全なJSONは、ジョブ出力の `changed-cells.json` に保存した。リポジトリのCSVには、セルを特定する項目と訂正前後の値・分母・候補数・保留数・保留理由を収録した。元の出力を `OUT` に指定すると、収録した7ファイルを照合できる。

```bash
.venv/bin/python -B knowledge/runs/run-i3449-sequence-error-propagation/record_review_audit.py \
  --source "$OUT" --check
```
