# 1コマ1点のボール位置比較

作りの違う検出器を、同じコマ・同じ採点で比べる（#4894）。どの方式も30 Hzの各コマで、しきい値をかけずに一番有力な1点を答える。

| ファイル | 役割 |
|---|---|
| `cases.py` | 入力のSHA-256固定、30 Hzのコマ、`observed`の正解、手前／奥・手首との距離、目視確認済みの点 |
| `predictions.py` | 予測の保存形式。採点はこの形式だけを読む |
| `scoring.py` | 指標、clip単位の区間、2つの検出器の比較 |
| `saved_candidates.py` / `scene_detector.py` / `position_prior.py` | i935の保存済み候補 / 標準sceneのX3D/CSN＋DPT / 位置の傾向だけの参照 |

## 決まりごと

- **コマ**：#4891の入力表の`frame`を使う。元動画は59.94 fpsなので、1コマおきとは一致しない（約8秒後に奇数コマへずれる）。
- **正解**：`kind == observed`の`xy_native`（1920×1080 px）だけ。testの注釈は開かない。
- **候補なし**：外れとして数え、`no_candidate`にも件数を出す。
- **集計**：視点 → clip → 全clipの順に平均する。95%区間はclipの再抽出（10,000回、seed 42）。全点をまとめた値は`pooled`。
- **`pair/first`・`pair/second`**：30 Hzの順番で2コマずつ組にした1・2枚目。元動画のコマ番号の偶奇ではない。
- **`court_half`・`wrist`**：#4891の公開3Dから決める。ラリー区間外は`court_half/unknown`。`near_wrist`は手首から100 px以内。
- **目視確認済みの点**：外部注釈やi935の候補を見て付けた印を含み、両者から独立していない。

## 2つの検出器の比較 `compare`

`--baseline`と`--candidate`には、1つの検出器の予測を**学習seedごとに1つずつ**並べる（1本でもよい）。どの値もclipごとに1つにまとめてから、上と同じclipの再抽出で区間を出す。

同じ側に並べた予測が、同じ検出器のseed違いでなければ、違う項目を示して止まる。比べるのはmanifestの`model`（末尾の`-s42`・`_s42`を除く）と`settings`の全項目。違ってよいのは、`seed`と、その予測自身のcheckpointの名前・SHAだけ。

- 追加学習の前と後は`settings`が同じになるので、`model`で見分ける。seed違いは末尾の`-s<seed>`だけを変え、作り方が違えば別の名前を付ける。
- いまの方式は、学習の更新数を`settings`に残さない。更新数だけが違う予測は、名前も同じなら止まらない。

| 値 | clip `c` での定義 |
|---|---|
| 率（`baseline`・`candidate`） | 視点の平均を、seedで平均する |
| 差（`difference`） | 同じclipの candidate − baseline |
| 見逃しの補完率（`recovery`） | baselineのseed `i` が64 pxを超えて外した点のうち、candidateのseed `j` が64 px以内に入れた割合。視点で平均し、`(i, j)`の全組み合わせで平均する |
| 参照との差（`recovery_minus_reference`） | 同じ見逃しに対する、candidateの補完率 − `--reference`の補完率 |
| 全部が外した点（`joint_misses`） | baselineのseed `i` と`--also-missed-by`の全部が外した点だけで、上の補完率と差を出す |

- **見逃しが0件**の視点とclipは、補完率が決まらないので平均から除く（0%とは数えない）。あるseedだけが0件のclipは、残りのseedで平均する。除いた視点とclipは`without_misses`にbaselineのseedの順で出し、使ったclip数は`clips`に出す。
- **`counts`・`pooled`**は全組み合わせの合計で、1点を`run_pairs`回数える。
- **区間はclipの選び方のばらつきだけ**を表し、seedのばらつきは含まない。seedごとの値は1本ずつ`compare`して確かめる。
- **`groups`**：全体、組の1・2枚目、`court_half`、`wrist`、カメラ。どの群にも同じ計算で区間を付ける。群の数だけ区間を見るので、1つが0を外れても偶然のことがある。

## 予測形式 `ball_top_point_predictions.v1`

1視点1ファイル`<clip>-<camera>.npz`と`manifest.json`。

| 配列 | 型 | 内容 |
|---|---|---|
| `frame` | int64 `[T]` | 元動画のコマ番号（入力表と同じ） |
| `xy` | float32 `[T,2]` | 1920×1080 px。画素中心が整数。候補なしはNaN |
| `score` | float32 `[T]` | 0〜1。候補なしは0 |
| `valid` | bool `[T]` | 候補の有無 |

新しい方式は`write_predictions`で書く。checkpointのSHA、データdigest、commit、未commitの変更の有無がmanifestに残る。未commitの変更（`uncommitted_source`）がある予測は、`score`・`compare`で警告を出し、止めない。`src/`全体を見る印なので、予測に関係しない変更でも付くため。どの予測に付いていたかは、採点の出力にも残る。

## 実行

```bash
E="python -m src.tasks.ball_detection.scripts.evaluate --mode top_point"
IN="--dataset <ball_detection/meiji> --timeline <match001-v1/inputs>"
$E saved-candidates $IN --evidence <i2741-v1> --output <dir>
$E position-prior $IN --output <dir>
$E scene-detector $IN --videos <matches/match_001/clips> --checkpoint <pt> --checkpoint-sha256 <sha> --model <name> --output <dir>
$E score $IN --teacher <match001-v1/teacher> --audit <audit-reference> --predictions <dir> --output <report.json>
$E compare $IN --teacher <match001-v1/teacher> --baseline <seed42のdir> <seed43のdir> \
  --candidate <seed42のdir> <seed43のdir> --reference <位置の傾向のdir> \
  --also-missed-by <i935のdir> --output <comparison.json>
```

パスはすべて絶対パス。既存の出力は上書きしない。`scene-detector`はCUDAを使うのでtraining queueから実行する。
