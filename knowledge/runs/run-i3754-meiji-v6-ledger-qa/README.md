# 明治 V6 事実台帳からの動画 QA

12種の設問は旧版1,993問から新版1,892問に変わった。減少が最大の同一選手・ペア比較は train 18問・val 6問減。途中の接触が `probable` または `uncertain` で、同じコート側の連続打球を確定できない。区間打数は train 13問・val 3問減。14問は接触の保留、train 2問は保存した注釈範囲の分断による。全体では108問減り、7問増え、対応した1,885問の答えが一致した。カメラ構成と窓は新版の仕様で生成した。

追加は、旧版で GT の結果が不明だったサーブ6問と、得点台帳から勝者側を答える1問。レビュー済み系列の現方針で `relax` は0件で、1,892問はすべて確定事実に基づく。全設問の根拠IDが教師読み出しと台帳に存在した。#3737 の固定出力にある6,266記録と個々の内容が一致し、コート側・着弾時刻・ネット通過・位置ゾーンの2,820記録が増えた。test は生成0問。所有者1・ingest 1・match context 1 の専用 DB を読み取り専用で使用した。

| 設問種 | train 旧→新 | val 旧→新 | train 一致/照合 | val 一致/照合 |
| --- | ---: | ---: | ---: | ---: |
| `contact_classification` | 412 → 396 | 109 → 104 | — | — |
| `same_player_pair_comparison` | 107 → 89 | 32 → 26 | — | 26/26 |
| `net_zone_player_count` | 200 → 191 | 55 → 54 | — | — |
| `shot_course` | 140 → 134 | 38 → 37 | — | — |
| `landing_line_call` | 136 → 130 | 33 → 32 | 107/107 | 26/26 |
| `shot_to_bounce_duration` | 151 → 144 | 40 → 39 | — | — |
| `net_split_time_comparison` | 148 → 141 | 39 → 38 | — | — |
| `bounce_within_fixed_window` | 94 → 88 | 27 → 26 | — | — |
| `interval_shot_count` | 47 → 34 | 10 → 7 | — | — |
| `serve_result` | 52 → 57 | 15 → 16 | 41/41 | 9/9 |
| `point_terminal_cause` | 41 → 41 | 10 → 10 | 1/1 | — |
| `point_winner_side` | 46 → 47 | 11 → 11 | 34/34 | 5/5 |

## 独立参照

train 183/183、val 66/66 が一致した。表の — は照合0件。出題アンカーを対応づけ、答えを構成する値を参照から計算した。打者比較は目視打者と GT 選手対応、勝者側は得点台帳の勝者とサーバー、終了原因は high の人手確認済み GT v2、サーブと着弾は監査が採用した参照を使用した。着弾はアウト方向まで一致を求めた。

サーブ結果・着弾の出典関係は事実監査の判定を使った。正式レビューで、返球系の出典名だけを理由に同一出典へ移す処理を除いた。独立照合は train 47→183、val 39→66。V4 接触や得点台帳の転記など、監査で共有を確認した参照は同一出典に計上した。独立参照なし、同一出典、参照未確定を個別に数えた。方針採用は train・val とも0問。 [一致率 CSV](agreement.csv)

`clip_006` は人手確認と得点台帳に食い違いが残る。終了原因は台帳で保留され、設問は生成されない。勝者側の設問は今回の教師読み出しが確定として返した得点台帳の値を使い、照合では参照未確定に数えた。

## #3694 の終了原因14件

14件のうち8件は現行の旧版と新版の両方にあり、`clip_041` のダブルフォルトを含む。終端時刻が空で原因が確定している記録は、終端の表示アンカーをクリップ末尾に置く。6件は両版とも除外。内訳は人手確認待ちの `clip_006` と、該当群の採用がない `other` の5件（`clip_007`、`clip_035`、`clip_046`、`clip_065`、`clip_067`）。[比較 JSON](comparison.json) の `terminal_exclusions_3694` に各記録のID、終端時刻、設問ID、根拠と未採用理由を収めた。

[増減した設問の対応表](changed-questions.csv)は split・クリップ・ポイント・種類・接触アンカーで対応づけた。区間打数とポイント単位の問いはポイントで対応づけた。[原因別 CSV](change-reasons.csv) は、一問に複数理由が当てはまる場合にそれぞれを数える。[独立に照合できた設問の CSV](independent-questions.csv)と [SHA-256](SHA256SUMS.txt)も保存した。全設問の対応表と参照の状態は再現コマンドが出力する。

## 再現

実装 commit `b918ad83f9ea15982e5fbee2064cc522c0df17cd` の repo root で実行する。`RUN_DIR` はこの bundle、`V2_DIR` は [先行監査](../run-i3718-meiji-v6-fact-hold-audit/README.md)が保存した `review-fixes/qa-recheck/qa`。接続先はレビュー済みの専用 DB と、GT 参照（match context 2）を持つ専用比較 DB。方針は [reviewed_sequence](../run-i3737-meiji-v6-fact-hold-policy/reviewed_sequence-policy.json)を使用する。

```bash
export OUT=outputs/issue-3754-repro
bash "$RUN_DIR/repro.sh"
```

旧版の再現は commit `4e6a44f47f61bf3091850b4957ad5866a8abe776` で行う。`V2_SNAPSHOT` は先行監査の `review-fixes/qa-recheck/snapshot.json`。#3696 の版を確認する場合は、同案件の `mixed_sft_3696/snapshot_meiji_v6.json` と `db_qa_dataset/` を指定する。カメラ・サンプルの設定をそれぞれの manifest と報告から取り出す。

```bash
export PYTHONPATH="$PWD"
.venv/bin/python "$RUN_DIR/verify-v2.py" "$V2_SNAPSHOT" "$V2_DIR" "$V2_REPRO_OUTPUT"
```

両方の旧版で、1,993問と均衡サンプル・集計・manifest の全ファイルが保存済みバイト列と一致した。#3696 のコードを設定した検証環境では、旧モデルで balanced train 1,698行と val 419行を読み、各 split の1行で既存のバンドルから動画を復元してプロンプトを作れた。混合 SFT キャッシュの読み込みテストも通過した。
