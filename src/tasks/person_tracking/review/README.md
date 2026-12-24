# Person Tracking の保存データレビュー

raw ID の観測区間、元画像/crop、選別後の実観測を同じframeで点検する読取専用UI。
追跡・特徴抽出・生成・自動レビューは実行しない。静的アセットはtask内にあり、frontend buildは不要。

## 起動

コードのあるworktreeの直下から実行する。`ROOT` は画像とposeを置いたrepoの絶対パス。
`--data-root` / `--artifact-root`と入力パスは絶対パスを要求し、各rootの外へ出るsymlinkも拒否する。

```bash
ROOT=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python \
  -m src.tasks.person_tracking.scripts.review_dataset \
  --data-root "$ROOT/data" --artifact-root "$ROOT/outputs" \
  --pose-dataset "$ROOT/data/player_detection/poses-web" \
  --pose-dataset "$ROOT/data/player_detection/poses-tracknet" \
  --pose-dataset "$ROOT/data/player_detection/poses-meiji" \
  --port 8896
```

`http://127.0.0.1:8896`を開く。`--pose-dataset` は読みたい出自だけ指定できる。
componentだけを読む場合は省略できる。`--store` / `--reference`は複数指定可能。
公開済みの試合は、`--artifact-root` に試合ディレクトリ、`--store` にその中の `clips/clip_NNN/scene` を絶対パスで指定する。
参照labelは指定したstoreのclipに対応するものを明示し、対応clipのないlabelや同じclipへの重複指定は停止する。
試合ディレクトリのラベル配置は [選手対応レビューの起動例](../../player_association/review/README.md#起動) を参照する。
E:にある元データを直接使う場合は、起動前に `ROOT=/mnt/wsl/tennis-data$ROOT` とする。

## 操作と表示の意味

- データの役割・source・split・clipを選ぶ。未生成/skipped/対応しない版は理由付きで列挙する。
- box上の`R`はraw tracker ID、`G`は保存GSIの未観測box。boxをクリックすると右のcropが切り替わる。
- slider・frame番号・左右キー・4fps再生で確認する。時刻は保存/復号PTS由来で、FPSから作らない。
- timelineは実観測・保存GSI・box欠損を区別する。クリックすると選択したID/frameへ移動する。
  保存ID区間は下段に表示し、匿名選手IDごとに色を分ける。右の区間ボタンは根拠frameへ移動する。
- 「実観測の途切れ」の前/欠測/後ボタンで連続性を点検する。未保存boxのcropは作らず、ラベルも付けない。
- 「選別前」は保存されたrawの人物枠と、記録があるときだけ関節点を表示する。「採用後」は採用した選手の姿勢を表示する。componentの「選別後」は保存コート候補maskに従う。
  コートgroup IDとraw tracker IDを同一視しない。欠損・GSIを選別へ加えない。
- 部分参照boxは別のoverlayとして表示し、raw IDへ自動対応させない。
  labelは保存観測boxの人物レビューで、未検出人物を被覆しない。独立RGB hashがlabelにないことも明記する。

poseのapprovedは匿名選手ID区間の採用であり、bbox/pose全体の精度保証ではない。
raw archiveにはGSI boxが保存されていないため、rawに存在しないboxは補間として描かない。
componentでは`person_tracks`の保存reconstruction maskを使う場合だけGSIを表示する。
照合cost・detector scoreがtrack観測に保存されていなければ、値を作らない。

## 入力契約と検証

[pose reader](../../player_detection/annotation/pose/README.md)で出自と選択clipの画像・frame・時刻を照合する。Webに別clipを追記した後も、対象clipが一致すれば閲覧できる。
採用済みclipではraw、レビュー画像と判定、採用後のposeのハッシュを照合し、
rawの実観測にID区間を当て直した結果を採用配列と比較する。
未採用clipのrawはそのまま表示し、非選手や空poseに変換しない。

component readerはscene indexの採用reference・依存lineage・descriptorと配列hashを照合し、
宣言されたsource動画のhash、復号frame数・寸法・実PTSを確認する。
source動画はdata root内の宣言pathに限定し、別動画を探索して代用しない。
読むのは、今のpipelineが出す版の`person_tracks`と`selected_player_tracks`だけで、選別maskは同じraw artifactを参照するものに限る。
別の版は理由付きで列挙し、変換しない。版を上げるときは`sources.py`の`TRACKS_CONTRACT`と`SELECTION_CONTRACT`も直す（単体試験が食い違いを検出する）。
モデル比較用の旧benchmark NPZはこのUIのreader対象外。方式と既定profileは[task README](../README.md)が正本。

```bash
.venv/bin/python -m pytest -n 2 \
  tests/unit/tasks/person_tracking/review/test_review.py --no-cov
```

テストfixtureは契約検査だけに使い、データレビュー画面の証拠には使わない。
