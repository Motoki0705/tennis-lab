# 単画像からのコート新視点生成

[研究課題 #5058](https://github.com/Motoki0705/tennis-lab/issues/5058) の既知カメラ条件を準備する。実験の経過は[研究記録](../../../knowledge/research/5058-court-nvs/state.md)を参照する。

```bash
.venv/bin/python -m src.synthetic_data_generation.novel_view.prepare --output outputs/synthetic_data_generation/generate/i5058-inputs/v1
```

`pairs.json` の会場ごとの値は探索・確認の区分、Court V3 の index SHA-256、参照・目標のゼロ始まりの行番号ペア。validation に限定し、同じ対象面の異なるカメラを使う。目標の KP14 は物理点順に再投影し、可視点を保存済み投影と照合する。描画時の可視性は画像内外の判定だけでは再現できないので記録済みのマスクを使う。

- `inputs/<case>/` に参照画像1枚と `scene.json` を出力する。OpenCV 軸の camera-to-world はメートル単位。画面全体を 1024 × 576 にリサイズし、光線計算用の内部行列は左上画素の中心を (0.5, 0.5) とする。ViewNeXt の near_depth には参照側の可視 KP14 深度の中央値を使う。
- 評価側の `truth/` は手元に残す。目標画像、投影点、可視性、入力のハッシュを含む。投影点は左上画素の中心が (0, 0) の座標。
- `check_l4.sh` は Colab の新規 L4 で `exec --script` に渡す単発の事前検査。入力アーカイブと上流ソースの SHA-256 を確認し、両モデルの光線を同じ参照座標系・メートルに揃えて、各カメラの四隅と内部2点を独立計算と照合する。重みのロード、モデル固有の並進正規化と画質の検査は含まない。
