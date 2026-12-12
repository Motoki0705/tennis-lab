# Ball checkpoint の入力契約

長系列のDPT・座標queryは保存時にモデル設定・入力契約・学習来歴を記録する。
復元と再開は [学習手順](../training/README.md#全重みfine-tuningと同run再開) を参照。
ConvNeXtの推論はLightningの保存設定を `heatmap.load_ball_checkpoint` で読み込む。

注釈の事前推論は固定した座標モデルまたは存在head付きモデルの重みを使う。
`coordinates.restore_coordinate_model` と `hybrid.restore_hybrid_model` がモデル設定と
入力契約を照合し、全重みを復元する。モデル固定や閾値の照合は [注釈](../annotation/README.md) を参照。

`input_channels` が欠けている保存済みqueryは、係数を含む前処理が既存 `RGBToMDD` と
一致する場合に2chとして復元する。5ch構成ではチャンネル数とRGB+MDD入力契約を要求する。
