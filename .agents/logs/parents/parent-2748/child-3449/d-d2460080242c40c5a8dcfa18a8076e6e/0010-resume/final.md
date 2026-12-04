新しい専用DBで未編集対照の照合が通過しました。C15は74候補、最初の停止 `clip_011`、投影ハッシュ、1,654セルと根拠が一致しました。C18のSQL監査は差分0件で、C21も1,646セルと根拠が一致しました。DPは18.259秒、DBは31,332,019 Bでした。

C22の劣化処理を共通入力に適用し、両方式からC21の統計へ渡す経路を実装しました。関連テスト34件とpre-commitが通過しました。測定前の最終照合ジョブを投入し、この経路での固定出力との一致と、78条件の時間・容量の見込みを確認します。本測定と採点はこれからです。

担当ブランチのHEADは `8903a6a5768fccd6fe7b22bec6224c34fab73a1b` です。[実行記録](https://github.com/Motoki0705/tennis-lab/blob/8903a6a5768fccd6fe7b22bec6224c34fab73a1b/knowledge/runs/run-i3449-sequence-error-propagation/README.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T185323Z_5b2ca6e58e79_c23-replay-preflight"]}}