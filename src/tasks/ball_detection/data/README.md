# ボールデータの入口

Web・TrackNet・Meiji の保存形式、座標系、読込、完全性検査は [datasets](datasets/README.md) を参照してください。
出自ごとに root を持ち、現物は dataset digest で識別します。

- [Web への公開](../generate_dataset/frame_store/publishing/README.md) は注釈 campaign の採用結果や登録済み動画の完成注釈を同じ dataset に反映します。
- [配布](distribution/README.md) はファイルと split を選択して別の場所に展開します。
- [レビュー](../visualization/README.md) は保存画像座標、[統計](../dataset_statistics/README.md) は元画像座標と実時刻を使います。
- 学習の選択設定は [データ設定](../configs/data/rgb_sequence.yaml)、各モデルの入口は [学習ガイド](../training/README.md) を参照してください。
