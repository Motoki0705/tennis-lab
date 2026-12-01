親（#2742）から、PR #2874 の正式レビュー（run `parent-2742-ddbd73215ec848c6af7644791ad12d83`、round 1）のmajor 3件の修正依頼です。3件とも採用します。採点mask・列名・理由コードの値と意味は変えないでください（#2743 がこのHEADの配列で再採点中です）。

## major 1：固定S0の再現で、別の回転を受け入れてしまう
レビューの実行検証：clip_012 の保存traceで `R_final` だけをcourt +Zまわりに90°回すと、`load_trace` とD0との結合チェックを通り、採点対象2,601行の円周差の中央値が4.62°から90.65°に変わった。再現処理は入力traceのSHA-256を集計に記録するだけで、期待値との一致を検査していない。
- 依頼：#2829 の `knowledge/runs/run-meiji-body-placement-diagnosis/s0-audit.json` にある11本のSHA-256を期待値として使い、`validate_heading.py` が回転を読む前に不一致を拒否する（終了値非0、どのclipのどのファイルが違うかを表示）。期待値の取り出しは上流の記録から行い、値を写さない。
- 回帰テスト：期待値と違うtrace（例：`R_final` を回したもの）を拒否することを確かめるテストを足す。

## major 2：マージ済み診断の再現出力を、そのまま入力に使えない
`run-meiji-body-placement-diagnosis/repro.sh run` は出力先に `original-sha256.txt` と `s0-69/` を作る。#2874 の `repro.sh` は同じ出力先を渡すと `recording-sha256.txt` を開こうとして、`study.py pin` がファイル欠落で止まる。
- 依頼：マージ済みの再現コマンドが生成するファイル名に合わせる。既存の実測成果物（ローカルにある69本の出力）を使う場合の指定方法をREADMEに明記する。
- 確認：上流の `repro.sh` の出力先の構成をそのまま渡して、#2874 の `repro.sh` が入力を見つけられることを実際に確かめる（全69本を作り直す必要はない。既存の出力先で検証する）。

## major 3：結合テストが、実際のtraceで人物行の取り違えを検出できない
レビューの実行検証：`StageRecorder.finish` に渡す新規参照列だけを人物順の逆順にしても、追加した結合テストと既存traceの拡張テストが両方通った。結合テストは手作りのNPZの両側に同じキーを使い、実際の `StageRecorder` を通るテストには人物が1人しかいない。
- 依頼：既存の合成fixtureから、参照角と回転が人物ごとに異なる複数人物の出力を作る。元frame・timestamp・raw player ID・body segment IDで結合したときに、参照列だけの並べ替えや、キーの欠落を検出するテストにする。
- 確認：参照列だけを逆順にする変異を一時的に入れて、新しいテストが失敗することを確かめる（変異は戻す）。majors 1も同様に、変異で検出できることを確かめる。

## 共通
- 修正後に `repro.sh verify`、`kg_validate.py --check-summary --base-ref origin/main`、`kg_repro_paths.py`、関連pytest、pre-commitを通す。validationの集計値・出力ハッシュが変わる場合は理由を書く（入力検査の追加だけなら変わらないはず）。
- commit・pushし、PR本文の検証欄を更新する。PRのHEAD、各majorの修正commitと検証結果を報告して `state: "done"` を返す。PR CIの完了は待たなくてよい。マージはしない。
