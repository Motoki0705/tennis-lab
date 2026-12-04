両版とも標準CLIの入力検証で停止しました。各版の作業先をDATA rootに設定したため、動画リンクが指すi2363の保存先がroot外と判定されました。ジョブ本体の経過は31.04秒で、モデル実行は0件です。 [失敗記録](https://github.com/Motoki0705/tennis-lab/issues/3304#issuecomment-7390987681)

作業用datasetと固定動画を含む共通のDATA rootに修正し、両版で7本・28動画のパス、ハッシュ、共有コートの照合をCPUで通しました。比較版と計算設定は引き継ぎ、出力先には専用の空ストアを用意しました。 [修正後の起動設定](https://github.com/Motoki0705/tennis-lab/blob/fa8baeb78aa6550ba4e279cf3d661f33d3961cbc/outputs/i3304-retry/launch.json)

**親への判断依頼**　修正した起動設定で、共有GPU queueへの再投入を1回許可してください。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}