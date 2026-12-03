E011 の独立再現ジョブを登録しました。候補 `849cdea7e6d973dab28ce6278d59cf8aaeead43b` と新規の評価用 detached checkout `9bdf7f649946b5942475cb6eb52db7cb39ac7c28` はともに clean で、v6 と D0 の manifest の SHA-256 は指定値と一致しました。

ジョブは validation 11 clip の参照・基準・候補の再生成と採点、関連 pytest を実行します。既定経路の追加照合では、固定 CLI が保存設定にない項目の明示を求めるため、候補 commit の新規4項目に本番の既定値を渡します。再生結果を受領後、E008・E002 との照合と回収行の品質集計を行います。[E011 実行記録](https://github.com/Motoki0705/tennis-lab/blob/849cdea7e6d973dab28ce6278d59cf8aaeead43b/outputs/e011/E011.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T050654Z_48bce1f4c8bc_i3308-e011-independent-validation"]}}