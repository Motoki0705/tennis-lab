# 明治 V6 事実台帳の保留監査

明治4視点 `video_000` の固定69クリップを使った。Web が使う `reviewed_sequence` の台帳には、系列推定と、同じ点に束ねた得点台帳・GT v2 の行がある。ラベルなし構成 `auto` は既知のクリップ境界、固定の V3 rule stream、自動連結と P0 を使った。Auto のボール3Dは固定リリースの2D注釈に由来する。GT 構成は V4 採用イベント、注釈 ID、`projects.json` と GT v2 を使う。両監査とも、同一リリース内で一致するクリップ時刻を検証してから、train 47本と val 11本を照合した。test 11本には件数だけを出した。 [固定 V6 の入力](../run-i3276-meiji-v6-analytics/README.md) · [GT v2](../run-i3494-terminal-cause-gt-v2/README.md)

## 照合の単位

- 保留予測の比較可能数は独立参照と予測を両方持つ記録数。独立参照ありで予測の欠けた件数も集計した。V4 注釈の接触を同じ V4 で照合した行や、得点台帳・GT を転記した行は同一出典に計上した。train の `clip_006` は人手の勝者・終了原因の確認待ちとして、影響する照合を保留した。
- Auto の接触は同一クリップ内で2フレーム以内の対応を時刻で1対1に取った。種別は対応づけの入力に使わない。対応のない行には参照なしを付けたため、比較可能数から接触検出の再現率は求められない。
- 打者は固定の目視 CSV による。train の目視ラベルはなく、val の一致を評価した。ID とペアは注釈で裏付けのある区間をすべて照合した。自動 ID の並べ替えは train の区間だけで推定し、両構成で同名に対応した。
- 着弾は `outcome-gt line-calls` と同じ区分で `in/out` を照合した。終了原因は `high` の `human_reviewed,human_corrected`、サーブは GT v2 の番号と成立の根拠が保存された結果を使った。区分、サーブの結果を支える根拠や GT の来歴は場面データに残した。

## 観測結果

レビュー済み構成の比較可能な保留予測は train 42/72、val 24/33。勝者の `multiple_candidates` は train 5/12、勝者ペアは4/10、得点前後のスコアは10/18と9/16だった。系列の最尤経路で予測が付いた99記録は、勝者22、勝者ペア21、得点前26、得点後27、サーブ番号3。現行の確定値の採否はそのまま。

Auto の比較可能な保留予測は train 371/441、val 100/112。種別の `contact_probable` は対応した接触で train 350/354、val 94/95。スコア前後は train 6/32、3/31だった。接触の母集団とスコアを分けて判断する必要がある。どちらの構成も、予測は独立参照がある保留の一部を覆う。レビュー済み構成では train 185件・val 47件、Auto では train 367件・val 102件が独立参照ありで予測なし。

確認済みの誤りはレビュー済み構成で train 2件・val 0件、Auto で train 5件・val 1件。対象が一つの試合なので、同じイベントの種別と細分類や、連続スコアは互いに独立な観測ではない。基準を変える場合は、件数と場面の両方で理由ごとに確かめる。test の採点は後段で保留基準を確定したときに行う。

## 生成物

- [reviewed_sequence の train・val 集計](reviewed_sequence-groups.csv) と [test 件数](reviewed_sequence-groups-test-counts.csv)
- [Auto の train・val 集計](auto-groups.csv) と [test 件数](auto-groups-test-counts.csv)
- [reviewed_sequence の根別集計](reviewed_sequence-roots.csv) と [Auto の根別集計](auto-roots.csv)。単独の根が解けたときにブロックがなくなる件数と、複数根も含む到達件数を載せた。
- [reviewed_sequence の QA 除外](reviewed_sequence-qa_exclusions.csv) と [Auto の QA 除外](auto-qa_exclusions.csv)。[reviewed_sequence の test 件数](reviewed_sequence-qa_exclusions-test-counts.csv) と [Auto の test 件数](auto-qa_exclusions-test-counts.csv)
- [先行台帳の no_candidate 727件の分類](no-candidate.md)
- 場面 JSON は台帳 ID をキーに、各記録の範囲とクリップごとに共有する座標、イベント、動画の相対パスを持つ。保留と、独立参照との比較で誤りだった確定を対象にした。実映像の画素は含まない。集計 JSON と場面 JSON の完全版はローカルに保存し、ハッシュを [実行記録](receipts.json) に残した。

## 現行 QA の照合

`db_qa.v2` の生成関数で、同じ DB から train 1,574・val 419の1,993問を生成した。終了原因は train 41/47・val 10/11で、終了フレームが空なら現行コードはクリップ末尾を使う。#3694 の調査時の train 33/47には終了フレーム空欄を除外する条件があった。集計表の除外は事実単位で、接触採否、観測着弾、語彙、固定窓、GT の結果・保留を数える。比較問を一つ作る条件や選手位置のフレーム選択はこの台帳の事実種別に対応しない。対象外の台帳行は予測を持たないため、その除外の分母は0になる。Auto の接触は現行 QA の V4 採用条件を満たさない。 [現在の QA の仕様](../../../src/tasks/event_vlm/db_qa/README.md)

top-level の `db_qa` CLI はこのチェックアウトで既存のパス初期化エラーが発生した。診断では同じ parser と snapshot・generate の関数を呼び出し、読み取り専用 DB から生成結果を確認した。監査の集計は `facts audit` CLI で生成した。

## 再現

実装の固定版は [実行記録](receipts.json) にある。PostgreSQL 17 と固定の依存を用意する。`DATA_ROOT` はデータルート、`RUN_DIR` はこの run のディレクトリ。レビュー済み DB は [V6 構築手順](../../../src/tennis_web/deployment/README.md) で用意する。台帳用 DB の読み取りは専用スコープを使う。

`prepare-comparison.sh` は run-i3276 の固定 V6 manifest、チェックサム、match_default ID、試合設定、得点台帳を確認する。同手順の oracle Auto と GT の取り込みだけを使い、GT には GT v2 と固定の目視サーブ観測を保存する。専用の `tennis-lab-3714-audit-v6` をループバックに公開し、同じクラスタに接続していることをスクリプトが確認する。初回の転記した GT v2 の SHA-256 の誤りは再実行前に除去し、依存の定数を使った。再実行で固定入力のハッシュがすべて一致した。

```bash
# ローカルの専用比較 DB と出力ディレクトリを設定する。
export PG_CONTAINER=tennis-lab-3714-audit-v6
export OUT=outputs/meiji-v6-hold-audit/build
bash "$RUN_DIR/prepare-comparison.sh"

# レビュー済み DB の読み取り URL と、別の比較 DB の GT URL を設定する。
export OUT=outputs/meiji-v6-hold-audit/reports AUDIT_MODE=reviewed_sequence TARGET_MATCH=1 GT_MATCH=2
bash "$RUN_DIR/repro.sh"

# 比較 DB の Auto を対象、同じ DB の GT を参照にする。
unset FACTS_REFERENCE_DATABASE_URL
# DATABASE_URL に専用比較 DB の接続先を設定する。
export AUDIT_MODE=auto TARGET_MATCH=1 GT_MATCH=2
bash "$RUN_DIR/repro.sh"

.venv/bin/python "$RUN_DIR/publish-tables.py" "$OUT" "$RUN_DIR"
```

基準版と実装版の各チェックアウトから、同じ読み取り URL を指定して `statistics-cells.py` を実行する。引数はモードと match context ID。実行例は `PYTHONPATH="$PWD" .venv/bin/python "$RUN_DIR/statistics-cells.py" reviewed_sequence 1`。全セルのレコードを比較する。場面の検証には同じスコープの `facts export` を `$OUT/<mode>-facts.json` に保存し、`verify-scenes.py <mode> "$OUT" "$DATA_ROOT"` を使う。

現行 QA の件数を再現する場合は、専用のレビュー済み DB を起動した状態で `PYTHONPATH="$PWD" .venv/bin/python "$RUN_DIR/repro-qa.py" outputs/meiji-v6-hold-audit/qa-check` を実行する。QA の出力は train と val に限定する。
