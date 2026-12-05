明治V6の69クリップ・330打球を調べ、`shot_pose.v1` の候補に**体幹の傾き**と**両膝の曲がり**を選びました。打点時刻を注釈の幅内で動かしたときの最大変化を、暫定的に体幹8°、膝12°までとし、それぞれ300本、265本が品質条件を満たしました。

フォアハンドの体幹傾斜は、成功96本で中央値16.0°（四分位範囲11.7–24.2°）、ミス6本で22.3°（15.2–22.7°）でした。分布は重なっており、1試合の観測からミスの種類と姿勢の関係は確定できません。

8候補の種類別集計と品質評価を記録し、analytics・API・3D表示の案を #3612 に投稿しました。同期映像への重ね合わせは4視点シート12組と低速動画2本を保存しました。[記録専用PR #3628](https://github.com/Motoki0705/tennis-lab/pull/3628) · [#3612の報告](https://github.com/Motoki0705/tennis-lab/issues/3612#issuecomment-7438713481) · [遮蔽の代表例（ローカル動画）](https://github.com/Motoki0705/tennis-lab/blob/7ba90f1bec1408deebf4fd47216584d478488475/outputs/shot-pose-research/overlays/clip_063_e003.mp4)

ブランチは `codex/parent-3538-issue-3612-primary`、HEADは `7ba90f1bec1408deebf4fd47216584d478488475` です。最終HEADで集計JSONと2図がバイト一致し、再現内の4検査、既存回帰2件、push前の規約テスト192件が通りました。PRのKnowledge CIはキューに入っています。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}