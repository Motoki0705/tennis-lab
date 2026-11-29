# 明治4カメラ V4 のポイント終了原因GT

[Issue #2753](https://github.com/Motoki0705/tennis-lab/issues/2753) の評価用規約 v1。明治4カメラ `video_000` の1試合、ソフトテニス・ダブルス9ゲームマッチの69クリップを対象にする。V4 manifestの `train` 47、`val` 11、`test` 11を使う。

## 入力と独立性

- 4視点の元動画とV4の `media/` で、着地点、ライン、ネット接触、選手の動きを目視する。V4の人手イベントから種類、詳細種別、フレーム、status、コート側、出典ID、採点内外を参照する。映像のクロップと時刻順のフレーム比較は目視の補助に使える。
- `projects.json` の確認済みwinner・server・before scoreと試合設定を使う。V4とスコアの結合には [score adapter](../../../src/tennis_scene/analytics/ingest/score_adapter.py) を使う。入力のSHA-256を下書きと確定版に記録する。読み込む注釈のファイルは固定V4のSHA256SUMSで照合する。
- 3Dボール、S4幾何、打者推定、評価対象の推定器の出力、試合音声、#2543の文字起こしはこの判定の入力から除外する。採点表に原因、映像で判断したラベル、確認メモを書き戻さない。

## 終了原因の判定

最初に得点を確定させた競技上の事象を採る。バウンドの判定は接地時の球と白線を比較する。ラインに触れた着地はイン。ラリーはダブルスの外側サイドラインを使う。サービスは対角のサービスコートを使う。

| `terminal_cause` | 確認する事象 | `terminal_event_id` |
|---|---|---|
| `net_error` | インプレーのラケット打球がネットまたはポストに阻まれ、その接触で失点。 | 対応するV4ネット接触。 |
| `out_long` | 相手側への最初の接地がベースライン後方で、サイドライン延長の間にある。 | 失点を決めた最初のバウンド。 |
| `out_wide` | 最初の接地がダブルスサイドライン外で、ベースラインより手前の深さにある。 | 同上。 |
| `out_both` | 最初の接地で奥行き・横幅の両方が外。 | 同上。 |
| `double_fault` | 同じポイントの第1サービス・第2サービスの両方がフォールト。 | 第2サービスを失点とした接触またはアウトのバウンド。 |
| `unreturned` | 合法打球が着地し、相手のラケットや身体に触れず返球が成立しない。合法サービスは `serve_ace`、ラリー打球は `rally_untouched`。 | ラケットに触れる前の第2バウンド。 |
| `other` | 下表の独立した終了事象を視認できる。 | 対応する反則の接触。網に触れず同じ側に落ちる場合は最初のバウンド。 |
| `unknown` | 着地、接触、プレー境界の確定に足りる視覚証拠がない。 | 同じ終端を共有する候補が確認できた場合のみ記録。 |

ラリー中にネットに触れてから合法的に相手コートへ入る打球はインプレーの継続。ネットポストの外側を通る合法球も同様。ネットに当たって相手コート外に着地した場合は着地によるアウトを採る。相手が実際に触れた返球はその後のネットミス、アウト、別の反則などを確認する。空振りは、合法着地と第2バウンドまでの非接触を確認できれば `unreturned` とする。次のショット注釈の有無だけから返球の成否を決めない。

| `other` の `cause_detail` | 条件 |
|---|---|
| `body_hit` | インプレーの球が身体や着衣に当たってその側が失点。サーブのノーバウンド時はダイレクトの規則を適用する。 |
| `double_hit` | 生きた球への2度のラケット接触を区別でき、その側が失点。2度のスイングだけでは保留。 |
| `net_touch` | インプレー中、選手の身体・着衣・ラケット等がネットまたはポストに触れて失点。 |
| `serve_volleyed_before_bounce` | ネットに触れていないサービスが第1バウンド前に相手のラケット・身体・着衣に触れて相手側が失点。サーブが先にネットに触れた場合はサービスレットの規則を適用する。 |
| `failed_to_clear_no_net` | 球はラケットに当たり、網に触れず打球側に落ちて返球不成立。 |
| `interference` | プレー妨害による失点を大きな動きや審判の可視の判定から確かめられる。 |
| `carry` / `racket_frame` | ラケット面上の保持、またはフレームにだけ触れて正しく返球できなかったことによる失点が確認できる。 |
| `fixture_contact` | 球や選手等の審判・審判台などへの接触で失点が確定する。 |
| `wrong_receiver` | レシーブ順が映像と試合の状態で確定しているときに、誤った側の選手のレシーブで失点が確定する。 |

サービスとレシーブの規則は [日本ソフトテニス連盟「ルールとマッチの進め方」](https://jsta.or.jp/wp-content/uploads/2026/04/rule_match.pdf)、レット、ダイレクト、インプレーの失点、ノーカウントの条件は [ISTF競技規則 25–30、34–36条](https://softtennis-istf.com/play/rules/) を参照した。

### サービス試行とやり直し

- `serve_attempts` は注釈のサービス接触を時系列で保持する。合法的なサービスとそれに続くプレーを確認できれば `in`。第1サービスのフォールト後は第2サービスに進む。物理的な原因が見えた場合は `fault_cause` に `net`、`long`、`wide`、`long_wide`、`other` を入れる。サービスの `long` はサービスラインの後方、`wide` は対角サービスボックスの横の境界外を指す。判読できない試行結果は `unknown` とし、物理原因を保留する。
- ネット接触後にサービスコートに入るなど、サービスレットの条件を満たせば `let` とし、同じ `serve_number` で `replay_index` を1増やす。第1フォールト後の第2サービスは `replay_index=0` から始める。レット後のバウンドやボール回収は終端イベントから除外する。
- 識別できるノーカウントはそのラリーの得点を取り消し、再開を新たな第1サービスとして扱う。このV4クリップ内では、通常の試行・レット・ノーカウントを区別できない区間がある。先行試行の結果が不明で後続の番号・再試行回数を確定できないときや、最初のサービスがクリップ冒頭から途切れているときは `null` を使う。終盤の確かな事象が確認済み得点の原因として分離できる場合は、その原因のconfidenceを独立に決める。
- 映像の途中切れ、遮蔽、見失い、意味が不明なまま採点内外が切り替わる区間では、元映像の前後も見て決定事象を探す。どのラリーが採点されたか判別できない場合は `unknown`。複数の得点にまたがるクリップから境界が特定できない場合も同様。この試合の各クリップに確認済みの手動得点が1件ずつある。

### 時刻、ID、勝者

- `deciding_contact_event_id` は失点につながった最後のラケット接触、`unreturned` では決めた側のラケット接触、ダブルフォールトでは2本目のサービス接触。反則で失点側のラケットに触れていない場合、または対応する注釈が不明なら `null`。 `deciding_contact_side` はその接触のV4コート側 `+1` / `-1` とし、対応が不明なら `null`。
- IDはV4の `source_event_id`。 `terminal_frame` は対応V4注釈のクリップ内0始まりフレーム、`terminal_time_s` は `terminal_frame / clip.fps` のクリップ内秒。元動画のカメラ時刻は `start_sec + terminal_time_s + offset_sec`。確かめた決定事象に対応するV4注釈がなければ、ID・フレーム・時刻をすべて `null` とする。特に無接触の得点で最初の合法バウンドだけが注釈済みの場合、第2バウンド時刻は欠測。V4採用外の事象でも、元のイベントIDがあり実際の終端と独立に確認できれば参照できる。デッドボールで終端を延ばさない。
- `point_key` と `match_point_key` はscore adapterに従う。同一点の複数クリップはクリップごとに1行を保持し、解決済みなら `match_point_key` を共有して評価の試合単位では1度だけ数える。照合不能の共通キーは `null`。この配布版では69キーがすべて一意だった。
- `winner_team` の正解は確認済みの `projects.json` のA/B。`winner_side` はクリップごとに、サービス接触のV4コート側と、確認済みserverとwinnerの一致で決める。映像の原因と接触側から読んだ得点側が手動勝者側と矛盾した場合は、下書きに `winner_consistency=conflict` と理由を残し、映像の判断を再確認して訂正する。 `consistent` は矛盾が検出されなかったことを表し、映像から得点側を決められない `unknown` も含む。 [手動記録を正とする人間の判断](https://github.com/Motoki0705/tennis-lab/issues/2809#issuecomment-7253622359)

### 確信度と人間確認

- `high` は原因と決定打球または失点機序を、少なくとも1視点の映像で追え、接触、着地点、軌道の変化等のうち原因を区別する証拠が見える状態。V4の `probable` が付いた事象も映像で確認できれば採れる。 `high` の原因にも終端時刻や先行試行の欠測が残り得る。
- `low` はラインの余裕が小さい、遮蔽で接触・着地が曖昧、別の終了原因が残る、終端候補に疑いがある、または手動winner側との矛盾がある状態。確認可能な暫定候補を残す。原因を選べない場合だけ `terminal_cause=unknown` とし、`undetermined_reason` を入れる。`line_unclear` は境界または着地側を特定できない場合、`net_contact_unclear` はネット接触の有無、`contact_unclear` は他の接触の有無・種類、`point_boundary_unclear` は採点範囲、`view_occluded` は一般的な遮蔽、`clip_truncated` は映像途切れ、`terminal_event_missing` は原因の判断に必要な事象がV4と映像で同定できない場合に使う。
- `rationale` に見たカメラ・フレーム付近の具体的な事象と得点側との整合を記録する。 `evidence.frames` は参照したクリップ内フレーム。元動画でクリップ外の反応を見た場合は根拠文に記す。UE/FEは記録項目から外す。
- 下書き由来は `ai_draft` と `ai:<model>`。人間が同じ内容を確認した行は `human_reviewed`、原因・detail・接触・終端・判定不能理由などのラベルを変えた行は `human_corrected` とし、両方とも `human:<reviewer-id>` を記録する。判定不能も確認結果として保存できる。確認対象外の行はAIの出典を保持する。

## 作成と確認

元映像、下書きJSON、人間の入力JSON、確認動画はローカルのデータ配下に置く。下書きは `data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.draft.v1.json`。同フォルダの `review_v1/index.html` をブラウザで開く。動画は4視点の2×2で、最後の打球前から終端候補の約1.5秒後までを収める。確認した行を入力してJSONをダウンロードするか、画面下の要約を共有する。レビューJSONには下書きのSHA-256を含める。

下書きの再生成は目視記録の2つのTSVから行う。TSVは同じデータディレクトリの `observations_v1/` に保存する。 `decisions.tsv` の `contact` と `terminal` は `e` を外したV4イベントID、`cameras` は番号、`frames` は0始まりの整数をコンマ区切りで入力する。欠けた値は `-`。 `serves.tsv` は映像で特定したレット、明確なフォールト、および先行の結果が判読不能な試行を指定する。残りのサービスは、人手イベントの相手側の実打球が続く場合と、目視で確認したエースの場合に `in` とする。

```bash
run=knowledge/runs/run-i2753-terminal-cause-gt
gt=data/tennis_multiview/processed/meiji_4cam/point_outcome_gt
PYTHONPATH=. .venv/bin/python -B "$run/build_draft.py" \
  --observations "$gt/observations_v1/decisions.tsv" \
  --service-observations "$gt/observations_v1/serves.tsv"
PYTHONPATH=. .venv/bin/python -B "$run/make_review.py"
```

`make_review.py --clip clip_NNN` はその確認動画だけを作る。複数指定できる。 `--page-only` は生成済みの全低確信クリップの動画を確認してHTMLを作る。元動画の音声トラックは出力しない。

## 確定版 v1

`data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json` の生バイトのSHA-256は `6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02`。確定版はこのパスとハッシュで固定する。

`video_000/clip_008` のAI下書きは、影の中のベースライン際で最初に接地した球をインと見誤り、`unreturned` と判定した。所有者が最後のボレーをロングと確認したため `out_long` に訂正した。決定打球は `e012`（f526、+Y側のバックハンドボレー）、終端は `e013`（f582、クリップ内9.7097秒の第1バウンド）。得点側A（−Y）と矛盾しない。サービスは `e001` の第1サービスが `in`。この行は `human_corrected`、`human:owner`、`high`。 [確認記録](https://github.com/Motoki0705/tennis-lab/issues/2809#issuecomment-7253622359)

| V4 split | 点数 | `net_error` | `out_long` | `out_wide` | `out_both` | `double_fault` | `unreturned` | `other` | `unknown` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 47 | 16 | 7 | 5 | 0 | 0 | 10 | 3 | 6 |
| val | 11 | 2 | 4 | 1 | 0 | 0 | 3 | 1 | 0 |
| test | 11 | 2 | 3 | 2 | 0 | 0 | 3 | 0 | 1 |
| 合計 | 69 | 20 | 14 | 8 | 0 | 0 | 16 | 4 | 7 |

| V4 split | `high` | `low` | `ai_draft` | `human_reviewed` | `human_corrected` |
|---|---:|---:|---:|---:|---:|
| train | 37 | 10 | 46 | 0 | 1 |
| val | 11 | 0 | 11 | 0 | 0 |
| test | 10 | 1 | 11 | 0 | 0 |
| 合計 | 58 | 11 | 68 | 0 | 1 |

所有者が個別に確認したのは `clip_008`。残り68点の `ai_draft` のうち11点は `low` のまま採用した。最終評価では全69点と、低確信11点を除く58点の両方を固定split別と全体で報告する。時刻誤差の母数は各集計でV4終端が存在する点とし、全点集計では56点、欠測は13点。手動得点の矛盾は0件。

凍結した下書き・目視記録を69点すべて実データと照合し、訂正を適用する。確定パスにファイルがある場合は生バイトを照合する。

```bash
PYTHONPATH=. .venv/bin/python -B knowledge/runs/run-i2753-terminal-cause-gt/finalize_gt.py
```
