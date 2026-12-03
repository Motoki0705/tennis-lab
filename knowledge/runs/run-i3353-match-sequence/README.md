# 明治 V6 の試合全体の系列推定方式の比較

**修正後も事前基準による判定は採用見送り。** 主条件の全試合 DP は `clip_011` を越えて69点をつなぎ、得点後の正解包含を11/69から69/69へ、勝者エンドの正しい確定を36/69から46/69へ改善した。2026-12-03 の例外採用は初回の結果に基づく人間の判断として記録する。 [事前計画](plan.md) · [修正後の固定設定](selection-after-review.json)

## 採否

修正後、val の `clip_033` で後続観測により勝者エンドを回復した。新規確定は1件で事前基準の2件に届かなかった。val の得点後と正解遷移の包含はそれぞれ10件改善し、安全性、境界・試行検出、継続性、候補の絞り込みの基準を満たした。固定後の2回目の test は `clip_028` の勝者エンドを新たに確定し、得点後の包含が10件増え、事前の test 基準を満たした。修正後の6条件で誤確定は0件だった。 [事前計画](plan.md) · [修正後の集計](review/metrics.json)

2026-12-03 に人間が、初回の全69点の完走、確定 +10件・誤確定0件、ゲーム終了8/9という全体の数値と、val 11本の小標本による偏りを理由に、全試合 DP を後続工程の本命として例外的に採用すると判断した。 [初回の集計](metrics.json) · [人間の判断の記録](https://github.com/Motoki0705/tennis-lab/issues/2755#issuecomment-7368669411)

## 事前登録からの逸脱

事前登録は、開発で設定を固定して test を一度だけ採点する手順だった。初回の固定評価後、PR #3376 の正式レビューで、点の対応が分岐した場合の確定、冒頭欠測時の試行番号、観測済みの点と同じクリップ内での欠測得点、観測の重複計上、開発出力の参照監査、固定出力の再取得手順に欠陥が見つかった。親の指示により6件を修正し、同じ6設定で train・val を再評価した。初回と同じ規則で選択を固定した後、6条件を1バッチで再実行して **2回目の test 採点**を行った。初回 test の全試合 DP は勝者エンド8/11、得点後の包含11/11、得点後の単一解正解1/11、誤確定0件で、事前の test 基準を満たした。 [レビュー対象の PR](https://github.com/Motoki0705/tennis-lab/pull/3376) · [初回の固定設定](selection.json) · [初回の集計](metrics.json)

主条件の69点を同じ参照と指標で比較した。候補数比は、点ごとに観測ありの候補数を同じグラフの規則のみの候補数で割った値の中央値。

| 指標 | C15 | 全試合 DP 初回 | 全試合 DP 修正後 |
|---|---:|---:|---:|
| 勝者エンドの正しい確定 | 36/69 | 46/69 | 46/69 |
| 得点後の単一解の正解 | 1/69 | 5/69 | 5/69 |
| 得点後の正解包含 | 11/69 | 69/69 | 69/69 |
| 正解遷移の包含 | 11/69 | 69/69 | 69/69 |
| ゲーム終了の照合 | 1/9 | 8/9 | 8/9 |
| 誤確定数（点の項目・サーブ試行） | 0 | 0 | 0 |
| 得点後の候補数の中央値／最大 | 0/6 | 2/6 | 2/8 |
| 得点後の候補数比（全体／val／test） | — | 0.61%／0.81%／0.42% | 0.70%／0.81%／0.81% |

参照なしの出力と採点は、点を特定する開始サーブと項目の値の合意を共に要求する。冒頭欠測時は先行フォルトを合法な試行の候補に残し、確認できない試行番号・レット再試行番号を保留する。観測サーブのある区間で最後の観測接触の後に coverage が欠ける場合、その観測点を残して未観測得点を0点または1点許す。同じ接触・同じ S3 ロスター区間の棄却と重みは群ごとに計上する。開発出力から全試合の参照監査を除いた。 [回帰テスト](../../../tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py)

## 条件と採点

主条件は V6 詳細注釈、観測境界、0–0で初期チーム・エンド・個人順が不明、`match_default` の自動 ID。試合全体の観測は元時刻順に使い、採点を train 47・val 11・test 11 に分けた。C15 は既存仕様に沿ってサービス側観測を使った。前向き DP と全試合 DP は C16 の選手観測を含む同じ候補グラフ上で比較した。全手法で C12 `jsta-2021.v1` と C15 の固定参照を使った。採点ファイルは候補生成・経路推定の後で読み込んだ。 [C15 の参照監査](../run-meiji-v6-annotated-sequence/README.md#評価用の正解と独立性) · [入力ハッシュと実行証拠](review/metrics.json)

## 主条件の修正後の結果

下表の個別項目は **正解／確定／参照**。点・ゲーム境界と試行検出は **照合／予測／参照**。項目ごとの確定精度・coverage・誤確定率と、各点の候補数・規則のみの対照に対する比も保存した。 [全指標](review/facts.csv) · [クリップ別結果](review/points.csv)

| 指標 | C15 | 前向き DP | 全試合 DP |
|---|---:|---:|---:|
| 勝者エンド | 36/36/69 | 36/36/69 | 46/46/69 |
| 得点前の単一解 | 2/2/69 | 4/4/69 | 6/6/69 |
| 得点後の単一解 | 1/1/69 | 0/0/69 | 5/5/69 |
| 得点後に正解を含む | 11/69 | 69/69 | 69/69 |
| 得点前後・勝者・サーブチーム・ゲーム成立を結んだ正解遷移を含む | 11/69 | 69/69 | 69/69 |
| 全正解遷移が同じ経路で接続 | 不成立 | 成立 | 成立 |
| ゲーム数の得点前／後で単一解が一致 | 5/4 | 27/17 | 27/26 |
| ゲーム終了 | 1/1/9 | 1/1/9 | 8/8/9 |
| 点の検出 | 69/74/69 | 69/69/69 | 69/69/69 |
| 点の開始／終端が許容幅内 | 68/68/69・36/36/56 | 69/69/69・36/36/56 | 69/69/69・36/36/56 |
| サーブ試行の検出 | 85/85/94 | 94/94/94 | 94/94/94 |
| サーブ試行番号とレット再試行番号 | 各73/73/78 | 各77/77/78 | 各77/77/78 |
| サーブ結果 | 60/60/79 | 60/60/79 | 60/60/79 |
| サービスエンド／左右 | 各68/68/69 | 各69/69/69 | 各69/69/69 |
| 終了原因 | 35/35/62 | 35/35/62 | 35/35/62 |
| 得点後の候補数の中央値／最大 | 0/6 | 4/13 | 2/8 |

得点後の単一解の誤りは3手法とも0件。勝者エンドの確定精度は3手法とも100%で、coverage は52.2%、52.2%、66.7%だった。絶対 A/B の勝者と順序には開幕のペア交換の曖昧さが残る。終了原因の参照は C1 の既知62件。全69行の来歴は AI 草案68件・人の訂正1件、信頼度は high 58件・low 11件だった。全試合 DP の原因確定は AI 草案との一致35件、人の訂正がある例は保留、high の一致は32/32確定だった。境界やサーブ時刻には入力注釈と参照で出典を共有する部分がある。

| split | 勝者エンドの正しい確定 C15 → 全試合 DP | 得点後の正解包含 C15 → 全試合 DP | 得点後の単一解正解 C15 → 全試合 DP |
|---|---:|---:|---:|
| train | 25/47 → 33/47 | 9/47 → 47/47 | 1/47 → 3/47 |
| val | 4/11 → 5/11 | 1/11 → 11/11 | 0/11 → 1/11 |
| test | 7/11 → 8/11 | 1/11 → 11/11 | 0/11 → 1/11 |

- C15 の停止は `clip_011` の1/74段で、62段が中断、再開0/1。両 DP は69クリップに連続したスコア候補を残し、停止0/69クリップ、再開の分母0だった。全試合 DP では `clip_011` の2試行を同じ点の候補に含み、得点後は候補182件（規則のみ）から2件に絞った。勝者と終了原因は保留した。
- Viterbi の最良経路は得点後39/47・9/11・9/11点で一致した。forward-backward が正解に割り当てた重みの平均負対数は train 0.845、val 1.122、test 0.900。train の6設定から平均負対数が最小になる境界修復コスト2を選んだ。選手係数3水準が同率だったため、事前のグリッド順で0.5に固定した。初回は同じ規則で選手係数0.5、境界修復コスト1を選んだ。 [修正後の固定設定](selection-after-review.json)

## 診断と計算量

| ID | 境界・初期条件 | C15 得点後の単一解／正解包含 | 全試合 DP 得点後の単一解／正解包含 | 全試合 DP 勝者エンドの正しい確定 | 条件の壁時計秒 |
|---|---|---:|---:|---:|---:|
| 自動 | observed・unknown | 1/11 | 5/69 | 46 | 27.42 |
| 自動 | observed・c2 | 6/11 | 39/69 | 46 | 10.14 |
| 自動 | oracle_clip・c2 | 35/69 | 42/69 | 46 | 4.92 |
| GT ID | observed・unknown | 1/11 | 5/69 | 46 | 26.32 |
| GT ID | observed・c2 | 6/11 | 39/69 | 46 | 11.93 |
| GT ID | oracle_clip・c2 | 29/69 | 42/69 | 46 | 6.51 |

いずれも参照69点、得点後の誤単一解0件。表の壁時計は観測読み込みから候補生成、全比較方式、採点まで。修正後の状態 ID には、既に棄却を計上したロスター区間の情報を含む。主条件の状態 ID は初回5,120から修正後50,336へ、辺は2,621,744から4,634,520本へ、最低棄却層の辺は318から364本へ増えた。修正後の主条件のピーク RSS は1,520,472 KiB、6条件の最大は1,520,744 KiB。固定後の6条件は合計83.95プロセス CPU 秒、ローカルジョブ124.84壁時計秒。修正後の開発評価を含む合計は112.54プロセス CPU 秒で、1条件120秒・2 GiB、全体45 CPU 分の予算内だった。評価範囲は公開クリップ列の連続性を前提とする明治1試合。 [初回の計時と候補数](metrics.json) · [修正後の計時と候補数](review/metrics.json)

## 再現

- 事前計画は `c1752ec4ba17d06ea3b7152560afab5bf7e2690b`。初回の開発は `c0ed7c3049e688300ff1d36e724f886623dfed63`、設定固定は `13e81bc66cad12188d24f9a757c9c22dc7a652b6`、固定後の実行は `a74bd093bae2980abc16b16004182471d16d1ea2`。初回の固定後ジョブは引数解析で終了して採点0件で、引数を直した後に6条件を1バッチで採点した。
- 修正後の開発は `0e3a9ff3e8be44ca70113d7a77c433554971dbf4`、設定固定と2回目の採点は `78d885b9c7b4e7dddd285b1484d1919fca21004d`。実行時の Python は3.11.15。 [初回の設定](selection.json) · [修正後の設定](selection-after-review.json)

### 固定出力から集計を復元

共有 Drive の `tennis_lab` 以下から、開発1ファイルと最終6条件の生 JSON を取得できる。各組は約4.4 MBで run の保存上限を超える。実行時のバイト SHA-256 と、再計測との照合用の SHA-256 は run に記録した。

| 組 | Drive の相対パス | ハッシュ | Git に保存した集計 |
|---|---|---|---|
| 初回 | `outputs/tennis_scene/evaluate/c18-match-sequence/a74bd093bae2980abc16b16004182471d16d1ea2` | [receipts-initial.json](receipts-initial.json) | [run 直下](metrics.json) |
| 修正後 | `outputs/tennis_scene/evaluate/c18-match-sequence/78d885b9c7b4e7dddd285b1484d1919fca21004d` | [receipts-after-review.json](receipts-after-review.json) | [review](review/metrics.json) |

修正後を取得し、固定時のバイトを照合してから集計する。初回は表の Drive パスとハッシュに替え、集計に `--selection knowledge/runs/run-i3353-match-sequence/selection.json` を加え、`cmp` の比較先を run 直下にする。 [Drive の接続設定](../../../.agents/skills/tennis-drive/references/commands.md#接続設定)

```bash
archive=outputs/match-sequence/fixed-review
mkdir -p outputs/match-sequence
.venv/bin/python .agents/skills/tennis-drive/scripts/drive.py --rclone-config "$HOME/.config/tennis-lab/rclone-drive.conf" download --verify outputs/tennis_scene/evaluate/c18-match-sequence/78d885b9c7b4e7dddd285b1484d1919fca21004d "$archive"
.venv/bin/python knowledge/runs/run-i3353-match-sequence/compare_reproduction.py fixed "$archive" knowledge/runs/run-i3353-match-sequence/receipts-after-review.json
.venv/bin/python knowledge/runs/run-i3353-match-sequence/summarize.py "$archive/development.json" "$archive/final" "$archive/summary"
for name in facts.csv points.csv metrics.json; do
  cmp "$archive/summary/$name" "knowledge/runs/run-i3353-match-sequence/review/$name" || exit
done
```

### 再実行結果の照合

修正後の固定設定と同じ推論コードを使う。C16 の `match-default.json` と `gt-id.json` を指定ディレクトリに用意する。入力 SHA-256 は `compare.py` が検査する。共有環境の依存が不足する場合は、`uv.lock` と同じ版を隔離したパス経由で読み込む。`rerun` は実行 HEAD、計時とピーク RSS を除き、候補数・採点・固定入力のハッシュなどを比較する。初回を照合するときは初回固定評価のコミットで `repro.sh` を実行し、照合には修正後の `compare_reproduction.py` と初回のハッシュを使う。 [C16 の再現手順](../run-meiji-v6-player-observations/README.md#再現) · [照合スクリプト](compare_reproduction.py)

```bash
rerun=outputs/match-sequence/rerun-review
mkdir "$rerun"
bash knowledge/runs/run-i3353-match-sequence/repro.sh development "$rerun/development" outputs/match-sequence/input
mv "$rerun/development/observed-unknown-match_default.json" "$rerun/development.json"
bash knowledge/runs/run-i3353-match-sequence/repro.sh final "$rerun/final" outputs/match-sequence/input
.venv/bin/python knowledge/runs/run-i3353-match-sequence/compare_reproduction.py rerun "$rerun" knowledge/runs/run-i3353-match-sequence/receipts-after-review.json
```
