# E001・E002 共通入力の事前検査

2026-12-26 に [入力作成と検査コード](../../../src/synthetic_data_generation/novel_view/README.md) を `97f95d1874fa9294c6fae9588b2a96ae7e2a0110` に固定した。既知の校正を使う条件に限定した。生成器への入力には目標画像、投影点、可視性を含めない。

## 入力選定

[固定行と各会場の index ダイジェスト](../../../src/synthetic_data_generation/novel_view/pairs.json) は生成前に選んだ。Court V3 の validation 内で同じ面・同じ物理点対応を持ち、各9点以上、共通で8点以上が可視の組を使う。カメラ中心間が0.8〜8 m、可視共通点の移動量中央値が長辺512換算で14 px 以上の候補について、回転差が約8°と約21°になる組を順に選んだ。選択済みの画像は再利用しない。

| 用途 | 会場 | 参照 → 目標の sample 番号 | カメラ中心間 (m) | 目標側可視点数 |
|---|---|---|---|---|
| 探索 | B00 | 1721 → 1723、2156 → 2159 | 1.95、2.94 | 10、10 |
| 探索 | B01 | 902 → 1514、890 → 897 | 2.39、7.01 | 10、12 |
| 確認 | B02 | 1906 → 1908、1873 → 1933 | 2.05、4.10 | 10、10 |
| 確認 | B03 | 1973 → 1975、1465 → 1917 | 2.07、4.18 | 10、10 |

```bash
.venv/bin/python -m src.synthetic_data_generation.novel_view.prepare --output outputs/i5058/pairs-v1
```

- 規定コートの投影と保存済みラベルの座標変換を照合した。参照80点、目標82点の計162点で、最大差は 1024 × 576 上で 2.42 × 10⁻¹³ px。これは座標変換の一致を表す。実写との一致や生成精度は未測定。
- 評価用 manifest の SHA-256 は `88af529b07e14bec4c27ee5d93a0e5c179fb9cebc088238a665fa5f44ef70ba6`。生成入力は Drive の `data/synthetic_data_generation/court-nvs-i5058-v1/inputs.tar` で、参照画像8枚とカメラ情報8件を含む。3,502,080 bytes を転送し、転送後の照合に成功した。アーカイブの SHA-256 は [GPU 検査スクリプト](../../../src/synthetic_data_generation/novel_view/check_gpu.sh)で検査する。

## L4 の割り当てと検査

- 初回の `i5058-rays-01` は 2026-12-26 14時23分40秒〜14時25分09秒（日本時間）。空きがなく `start` は終了コード4。割り当て・ジョブ投入とも0件、解放確認時の稼働 VM は0台、残高変化なし。生成要求も0件なので精度集計の対象外。
- 2回目の `i5058-rays-02` は 14時28分21秒に開始。Colab のセッション記録で確保は15時59分04秒、解放は16時00分13秒。初期設定中の SSH 接続エラーで検査ジョブは未投入。解放後は稼働 VM 0台。空き待ち約91分を GPU 利用時間には計上しない。

## E001 の重みとカメラ変換

[SEVA v1.1](https://huggingface.co/stabilityai/stable-virtual-camera) の重みを取得した。最初の Xet 転送では 402,431,141 bytes 以降の保存が1時間以上進まず、途中まで取得した内容を使って HTTPS の範囲指定で再開した。5,056,009,640 bytes の SHA-256 は配布元と一致。公式実装の全1,146テンソルのキーと形状が一致し、非公開 Drive への転送後にも照合できた。重みそのものは Git に含めない。

[旧 VAE の取得先](https://github.com/Stability-AI/stable-virtual-camera/issues/92) は HTTP 404 だった。[sd2-community](https://huggingface.co/sd2-community/stable-diffusion-2-1-base)、[Manojb](https://huggingface.co/Manojb/stable-diffusion-2-1-base)、[LanguageMachines](https://huggingface.co/LanguageMachines/stable-diffusion-2-1-base) の保存版で VAE の重みの SHA-256 と設定の Git blob ID が一致した。元配布先との直接照合はできないため、取得元を [sd2-community の固定版](../../../src/synthetic_data_generation/novel_view/seva_assets.json) として明示する。

CPU 上で公式 `get_value_dict` に全8組を渡し、参照だけが観測済み、両カメラが有効、光線の形状が 2 × 6 × 72 × 128 で全値が有限、正規化後のカメラ間距離が指定倍率の2倍であることを確認した。倍率は0.1019〜0.3189。モデルの推論は未実施。
