# Ball checkpoint の入力契約

長系列のDPT・座標queryは保存時にモデル設定・入力契約・学習来歴を記録する。
復元と再開は [学習手順](../training/README.md#全重みfine-tuningと同run再開) を参照。
ConvNeXtの推論はLightningの保存設定を `heatmap.load_ball_checkpoint` で読み込む。

[注釈の事前推論](../annotation/README.md)とsceneは同じConvNeXt読込・推論経路を使う。
