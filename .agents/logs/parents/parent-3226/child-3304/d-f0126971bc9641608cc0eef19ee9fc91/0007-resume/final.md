ULP分析を再現しました。有効356,790点のうち19,598点に差があり、1 µmを超えた `clip_022` の5点では、変化した座標成分の差は1〜3 ULPでした。各クリップの件数、分布、5点の前後座標を保存しました。三角測量の受入判定は人間の判断待ちです。 [ULP分析結果](https://github.com/Motoki0705/tennis-lab/blob/fa8baeb78aa6550ba4e279cf3d661f33d3961cbc/outputs/i3304-retry/triangulation-ulp.json)

C1の模擬で標準完了後に多視点を始めると、2,949.56秒から3,144.27秒へ延びました。この実行順の寄与は模擬上194.70秒です。

下流の全配列と識別値の照合、spanとNVMLの集計を独立ジョブに投入しました。span集計は多視点のモデル名の扱いを修正し、保存済み記録で確認して再投入しました。knowledgeの下書きは構造と再現パスの検査を通過しています。ジョブ結果の反映、コミット、pushが残っています。 [#3304の証拠](https://github.com/Motoki0705/tennis-lab/issues/3304#issuecomment-7396474870)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T000644Z_8f6068390b1b_i3304-spans","20261204T000456Z_84d0c8bb097c_i3304-artifacts"]}}