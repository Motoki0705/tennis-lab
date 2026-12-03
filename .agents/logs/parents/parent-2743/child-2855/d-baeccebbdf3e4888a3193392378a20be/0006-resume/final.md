人間確認用のvalidation比較動画8本と、全544 frameの[連結版](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/all-windows.mp4)を作成しました。同期4視点にplayer ID・検出bbox・収録元frameを表示し、E0・E5・E6の3Dを同一視点・縮尺で並べています。緑のmeshは補間を含みます。

| 動画 | clip内frame | 見どころ |
|---|---:|---|
| [033 P5](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/01-033-p5-gap.mp4) | 333–402 | f364–371の8 frameでE5・E6がposeを補完 |
| [023 P6](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/02-023-p6-turn.mp4) | 1303–1382 | 幾何参照が支持する旋回の時刻・振幅・足運び |
| [023 P4・改善例](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/03-023-p4-heading-improves.mp4) | 1538–1602 | E6で参照との差が縮まった後の残差 |
| [023 P4・悪化例](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/04-023-p4-heading-worsens.mp4) | 1243–1307 | E6で参照との差が増えた区間 |
| [012 P3・急変](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/05-012-p3-fast-change.mp4) | 751–817 | ID接戦を伴う急変時の中間姿勢と遅れ |
| [012 P3・分散](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/06-012-p3-spread-change.mp4) | 240–310 | E6で急変が分散した後に到達する向き |
| [022 P20](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/07-022-p20-reappearance.mp4) | 288–350 | 先頭側の欠落に補完はなく、全構成でf320にmeshが再出現 |
| [024 P1](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/08-024-p1-blender-pc2.mp4) | 198–260 | f229の既定PC2は辺長中央値59.47%。E5のSMPL再生成と同じ視点・縮尺で比較 |

静止画は各窓1枚と、024 f229のPC2対E5の等倍比較1枚です。既存PC2の描画を含め、全処理をCPUで実行しました。 [動画と静止画の一覧](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/README.md) · [024の等倍比較](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/024-f0229-pc2-vs-e5.png)

MP4計9本を全frame復号し、1920×1008、60000/1001 fps、frame数、連番PTSを照合しました。`ffprobe`でも全9本の復号とframe数を再確認しました。ジョブ `20261129T093300Z_d591e384d2a3_i2855-val-review-video` は終了値0、サービス実測212.236秒、描画・検証処理204.322秒です。 [読み戻し記録](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/turn4-videos/verification.json) · [子issueの実行証拠](https://github.com/Motoki0705/tennis-lab/issues/2855#issuecomment-7253844841)

95%区間上限で確定した[validation記録](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/validation-record-draft.json)のSHA-256は `533729de3b658ffe266314e1b7ace6035ed58d0cd7c274c6b3c05dbffc1c9af0` です。比較CLIの照合は成功済みです。比較CLIのHEADは `dc1e2454fec9629a00b2222a51b51e19ec576d6c`。PRは未作成で、testのclip・指標は未読です。#2874は未mergeで、merge版の配列照合と親issueへの事前登録がtest開始前に残っています。 [照合証拠](https://github.com/Motoki0705/tennis-lab/blob/dc1e2454fec9629a00b2222a51b51e19ec576d6c/outputs/validation-2855/validation-record-draft-evidence.json)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}