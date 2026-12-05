# 親の判断: 現 HEAD 用の環境を別 root に作る（提案を承認する）

- 現 HEAD 用の環境を、meiji-ia の別 root（例 `[local path]`）に、`tennis-meiji-ia` skill の bootstrap 手順で作る。CPU の LSF ジョブで行う。
- 重み・val の梱包は既存の root のものを再利用する（SHA-256 を照合する）。再ダウンロードしない。
- 既存の `eval-3388`・`train-3445` の root は変えない。環境照合の検査を緩めたり、飛ばしたりしない。
- 以後の A0・A1 の評価と学習は、この新しい root で行う。途中で HEAD を変えて環境入力が変わった場合も、同じ方針（別 root）にする。
- bootstrap が終わったら、そのまま前の指示の 2〜4 の段階に進む。

ほかの指示は変えない。
