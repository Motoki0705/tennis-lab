[#3187](https://github.com/Motoki0705/tennis-lab/pull/3187) をreadyで作成しました。branchは `codex/parent-2750-issue-3135-primary`、HEADは `a221cab54f2976716dc2e5117f6e5d1b33c4dc06` です。[PR CIはキュー登録済みです](https://github.com/Motoki0705/tennis-lab/actions/runs/46698908722)。

V4の69クリップから、前2秒・後3秒の最大窓をoracle 620件、上流候補727件について生成しました。完全版は **23.99 GB**、MP4は4,392本です。4,536ファイルすべてのSHA-256照合が通過しました。[生成・照合記録](https://github.com/Motoki0705/tennis-lab/blob/a221cab54f2976716dc2e5117f6e5d1b33c4dc06/knowledge/reports/meiji-v4-event-vlm-inputs.md)

照合結果はTP 558件、誤分類2件、重複0件、時刻ずれ16件、その他FP 20件、FN 61件でした。採点対象外131件のうち122件はV4除外注釈の近傍です。採点対象候補の非TP割合はtrain 6.88%、val 4.90%、test 5.75%でした。trainは検出器が学習に使った映像への推論です。

pre-commit、関連pytest 35件（新規24件）、push前規約テスト424件が通過しました。PR HEADで1クリップを再生成し、完全版と候補・窓の各8行、MP4全16本、教師シート全3ページが一致しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}