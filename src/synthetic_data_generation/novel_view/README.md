# 単画像からのコート新視点生成

[研究課題 #5058](https://github.com/Motoki0705/tennis-lab/issues/5058) の既知カメラ条件を準備する。実験の経過は[研究記録](../../../knowledge/research/5058-court-nvs/state.md)を参照する。

```bash
.venv/bin/python -m src.synthetic_data_generation.novel_view.prepare --output outputs/synthetic_data_generation/generate/i5058-inputs/v1
```

`pairs.json` の会場ごとの値は探索・確認の区分、Court V3 の index SHA-256、参照・目標のゼロ始まりの行番号ペア。validation に限定し、同じ対象面の異なるカメラを使う。目標の KP14 は物理点順に再投影し、可視点を保存済み投影と照合する。描画時の可視性は画像内外の判定だけでは再現できないので記録済みのマスクを使う。

- `inputs/<case>/` に参照画像1枚と `scene.json` を出力する。OpenCV 軸の camera-to-world はメートル単位。画面全体を 1024 × 576 にリサイズし、光線計算用の内部行列は左上画素の中心を (0.5, 0.5) とする。ViewNeXt の near_depth には参照側の可視 KP14 深度の中央値を使う。
- 評価側の `truth/` は手元に残す。目標画像、投影点、可視性、入力のハッシュを含む。投影点は左上画素の中心が (0, 0) の座標。
- `check_gpu.sh` は Colab の新規 T4 で `exec --script` に渡す単発の事前検査。入力アーカイブと上流ソースの SHA-256 を確認し、両モデルの光線を同じ参照座標系・メートルに揃えて、各カメラの四隅と内部2点を独立計算と照合する。重みのロード、モデル固有の並進正規化と画質の検査は含まない。

## E001 の SEVA v1.1

新規 T4 での一括処理は次の形で行う。出力は未使用の実行名にする。

```bash
out=outputs/synthetic_data_generation/generate/i5058-seva/e001-a05
.agents/skills/tennis-colab/scripts/colab.py exec "$session" --job e001-a05 --persist "$out" \
  --script src/synthetic_data_generation/novel_view/seva_colab.sh -- "$out"
```

`seva_colab.sh` は光線検査に成功した場合のみ推論へ進む。[重み一覧](seva_assets.json) の各ファイルを Drive から取得し、サイズと SHA-256 を検査する。公式コードは VM の一時領域に展開し、VAE と CLIP のコンストラクタに渡す参照先をローカルの固定ファイルに変更する。型注釈のためだけに読み込む Gradio を省く。T4 で使う注意計算は PyTorch の `SDPBackend.EFFICIENT_ATTENTION` に固定する。上流の FlashAttention 指定を1か所だけ置換し、モデルのダウンロード前に小さな FP16 入力で照合する。SEVA 本体のキーと形状は厳密に照合する。

カメラ2台で公式 `get_value_dict` が使う正規化の分母はカメラ中心間距離の半分になる。[単画像の尺度の曖昧さ](https://arxiv.org/html/2503.14489v1)に対し、基準条件の `camera_scale` にカメラ中心間距離を参照側の可視点深度中央値で割った値を渡す。これで移動量の大小を維持し、参照深度がモデル空間で2になる。

並進の補正を試すときは、新しいジョブ名と保存先を指定し、上のコマンドの末尾に `--trial small-angle` を付ける。固定8組の名前とカメラ回転角（8°または21°の±0.1°以内）を照合し、約8°の4組だけを処理する。全4組の `camera_scale` を一律1.35倍し、補正前後の値を保存する。入力写真、内部行列、回転と評価側のカメラは変更しない。既定の `baseline` は8組すべてを補正せずに処理する。

上流の `pad_indices` と `assemble` で参照1枚と未観測の目標20枠を作り、参照だけを画像条件とする。採用する出力は最初の目標枠に固定する。画角は両方ともリサイズ後の K を幅・高さで正規化する。推論は seed 42、50ステップ、MultiviewCFG（2.0、下限1.2）。重みは無変更で、ホストへの再転送を避けるため、SEVA 本体は GPU に保持する。条件あり・なしのバッチは別々に処理し、VAE と CLIP は使用時のみ GPU に置く。各試行の最初の参照画像は生成前に VAE だけで再構成し、入力復元時の飽和と目標生成時の飽和を区別する。1組1枚の生成画像、倍率、推論秒数、メモリのピーク、初回ロード時間と環境を記録する。準備や推論が途中で失敗した場合は、完了分を保存してその試行を止める。

## 上流ソースの準備

Colab から GitHub の個々のファイルを取得すると一時的な HTTP 503 で検査前に止まることがある。手元で [SEVA](https://github.com/Stability-AI/stable-virtual-camera) と [ViewNeXt](https://github.com/phai-lab/ViewNext) の指定コミットを取得し、次の2ファイルを Drive の `third_party/court-nvs-i5058-v1/` に保存した。`sources.py` がアーカイブの SHA-256 と埋め込まれた Git コミットを検証した後でのみ展開する。

```bash
git -C "$SEVA" archive --format=tar fe19948e9b7bea261ab2db780a59656131404a83 LICENSE seva > SEVA-fe19948e.tar
git -C "$VIEWNEXT" archive --format=tar 15568e71b1a188d24212b555874e6ac6c6a45182 LICENSE NOTICE diffsynth/nvs/cameras.py > ViewNext-cameras-15568e71.tar
```

## 実写真の単発検証

`--trial web` では [W00 の出典・校正と判定条件](../../../knowledge/research/5058-court-nvs/experiments/E001.md) に従い、別の入力アーカイブ `data/synthetic_data_generation/court-nvs-i5058-w00-v1/inputs.tar` を使う。収録するのは W00 の参照画像1枚とカメラ条件だけ。推定したカメラ条件の検証は既知カメラの8組と分ける。推論は基準の並進尺度、参照の VAE 復元も W00 を使う。写真とそのサイズ変更版には [KeepActive.com.au](https://keepactive.com.au/) の[出典と利用条件](https://commons.wikimedia.org/wiki/File:Empty_clay_tennis_court_in_Melbourne_Australia_looking_down_the_middle.jpg)を添える。

## E003 の学習動作確認

[実験条件と採否](../../../knowledge/research/5058-court-nvs/experiments/E003.md) に従い、B00 と B01 の train だけを含む専用アーカイブを作る。通常の推論用アーカイブは変更しない。画像とカメラは `inputs` に、目標画像とペア情報は `supervision` に分ける。

```bash
d=outputs/i5058/ft-probe-v1
.venv/bin/python -m src.synthetic_data_generation.novel_view.prepare --train-probe --output "$d"
tar --sort=name --mtime='UTC 2020-01-01' --owner=0 --group=0 --numeric-owner --mode=u+rwX,go+rX -C "$d" -cf "$d/inputs.tar" inputs supervision
```

Drive の `data/synthetic_data_generation/court-nvs-i5058-ft-probe-v1/inputs.tar` が入力になる。アーカイブの照合、実機の光線検査、学習データの照合に成功すると、固定した SEVA に教師あり更新を行う。新規の T4 と未使用の出力先で次のように実行する。

```bash
out=outputs/synthetic_data_generation/train/i5058-seva/e003-a01
.agents/skills/tennis-colab/scripts/colab.py exec "$session" --job e003-a01 --persist "$out" \
  --script src/synthetic_data_generation/novel_view/seva_colab.sh -- "$out" --train-probe
```

学習の各ステップは `step-*.json` に記録する。更新した層の重みだけを `camera.safetensors` に保存し、元の値に戻してから保存済みの重みを読み込む。出力の照合後にだけ `training.json` を作る。オプティマイザを含む学習再開用ファイルや精度評価用の生成画像はこの動作確認では保存しない。

### 学習用128組での更新

`--train` は [train_pairs.json](train_pairs.json) の各会場64組を使う。行番号は E001 と同じくゼロ始まり。学習用の入力だけに目標画像、元の撮影軌道グループと目標画像の SHA-256 を含める。Drive 上の入力は `data/synthetic_data_generation/court-nvs-i5058-ft-train-v1/inputs.tar` に分けた。

```bash
d=outputs/i5058/ft-train-v1
.venv/bin/python -m src.synthetic_data_generation.novel_view.prepare --train --output "$d"
tar --sort=name --mtime='UTC 2020-01-01' --owner=0 --group=0 --numeric-owner --mode=u+rwX,go+rX -C "$d" -cf "$d/inputs.tar" inputs supervision
out=outputs/synthetic_data_generation/train/i5058-seva/e003-a02
.agents/skills/tennis-colab/scripts/colab.py exec "$session" --job e003-a02 --persist "$out" \
  --script src/synthetic_data_generation/novel_view/seva_colab.sh -- "$out" --train
```

`configuration.json` に実行設定、`progress.json` に16ステップごとの累積記録、`epoch-*.pt` に各周のカメラ層・オプティマイザ・勾配スケーラーの状態を保存する。最終成果物は動作確認と同じく `training.json` と `camera.safetensors`。途中保存だけでは完了としない。学習専用の重みは非公開の Drive に保存する。

### 追加学習後の位置精度の評価

E003 a02 の512ステップ目だけを使う。入力データ・倍率と生成条件は E001 a05 と共通で、教師画像のアーカイブは読み込まない。新規の T4 で実行する。

```bash
out=outputs/synthetic_data_generation/generate/i5058-seva/e003-a03
.agents/skills/tennis-colab/scripts/colab.py exec "$session" --job e003-a03 --persist "$out" \
  --script src/synthetic_data_generation/novel_view/seva_colab.sh -- "$out" --trial ft-512
```

[カメラ層の読込処理](camera_weights.py) で Drive 上のファイルと SHA-256、上流の版、更新する6テンソルの名前・形・型・有限性を検査する。公開重みを厳密に読み込んだ後にカメラ層だけを上書きし、読み戻した全値が保存値と一致した場合に限り生成する。`run.json` の `camera_checkpoint_sha256` に適用した版を残す。

### 指定した視点の白線を条件に加える実験

`court_frames` はカメラと対象面を固定リストと照合し、参照画像に結び付いたコートからシーンへの剛体変換と `scene.json` の SHA-256 だけを出力する。元の撮影条件や学習・評価ペアは書き換えない。学習時は `train.json` のみを使う。

```bash
d=outputs/i5058/line-conditions-v1
mkdir "$d"
.venv/bin/python -m src.synthetic_data_generation.novel_view.court_frames --train --inputs outputs/i5058/ft-train-v1/inputs --output "$d/train.json"
.venv/bin/python -m src.synthetic_data_generation.novel_view.court_frames --inputs outputs/i5058/pairs-v1/inputs --output "$d/validation.json"
.agents/skills/tennis-drive/scripts/drive.py upload "$d" data/synthetic_data_generation/court-nvs-i5058-frames-v1
out=outputs/synthetic_data_generation/train/i5058-seva/e003-a04
.agents/skills/tennis-colab/scripts/colab.py exec "$session" --job e003-a04 --persist "$out" \
  --script src/synthetic_data_generation/novel_view/seva_colab.sh -- "$out" --train-lines
```

[line_condition.py](line_condition.py) は規定コートの地面の線分を指定カメラで投影する。カメラの背後と画面外を同次座標で切り落としてから画素ごとに最も近い線分への距離を測り、標準偏差1.25画素のガウス関数で強度に変換する。8×8画素を64チャンネルに並べ替え、目標枠だけに与える。ネットや背景の画像、採点用の点・可視性、目標の写真は投影処理に使わない。

既存の6チャンネルの光線と合わせて、出力側の3ブロックでだけ70チャンネルを受け取る。追加した入力に対する重みの初期値はゼロ。先行ブロックでは光線の6チャンネルだけを渡す。学習後には同一の重み・入力・時刻・ノイズで、白線入力だけを消した場合と予測値が異なることも検査する。

### 白線を条件にした重みの評価

a04 の最終重みと `court-nvs-i5058-frames-v1/validation.json` を使う。学習時と同じ方式で、評価用の8組それぞれに指定したカメラから白線の位置を再計算する。生成画像は1024×576。各回の条件あり・なしの21枠を分けた後で、両方の目標枠に同じ位置情報を追加し、参照枠はゼロに保つ。画像条件と結合する光線は変更しない。実験全体の重みと座標変換ファイルの SHA-256 は `run.json` に、各組の位置情報の SHA-256 は各画像と同名の JSON に記録する。

```bash
out=outputs/synthetic_data_generation/generate/i5058-seva/e003-a05
.agents/skills/tennis-colab/scripts/colab.py exec "$session" --job e003-a05 --persist "$out" \
  --script src/synthetic_data_generation/novel_view/seva_colab.sh -- "$out" --trial ft-lines-512
```
