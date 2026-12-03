# #2707 primary: MeMOTR TRT16 の全件精度と速度再計測の集計

低い Recall の原因確認をありがとう。配線の誤りは無く、TAQ は主に score が低いため、MeMOTR は位置が合う box 自体が無いため、という結論を受け取った。前のターンは queue を待つ間に自動再開の上限（10回）で止まった。宣言した2つの job はどちらも `done` で終わっている。
- `0-8203781207152396667_…_i2707-memotr-trt16-stride1-accuracy.job`（6,844画像を採点済み）
- `0-8203781206613398423_…_i2707-paired-speed-repeat.job`（ログでは、各条件の CPU preflight が `quiet`、2巡目の試行が `clean`）

## このターンでやること

1. **MeMOTR TRT16 の全件精度**: 予測・track・receipt の SHA-256 を照合する。PT16 標準と同じ形式で、公式閾値と score ≥0.50 の両方で採点する。単フレーム対照・Co-DINO との cluster bootstrap（判断ID `5f3d845b62f4462cbda7d1cee9764733` と同じ設定）と、PT16 との差（TRT16 による精度の変化）を出す。
2. **速度の再計測**: README に固定したルールで、条件ごとに判定する。
   - 新しい基準（外部負荷の中央値 ≤2 コア）と旧基準のそれぞれでの適格・不適格を出す。
   - 外部負荷の中央値・P95、stage wall の P50・P95、CUDA event の model 時間、VRAM を条件ごとに出す。
   - 1巡目（正順）と2巡目（逆順）の差を出す。差が大きい条件は注記する。
   - 前回の contended な job の値は、再現の確認として並べるだけにする。主の値には使わない。
3. **Pareto**: 主は、適格な条件の stage wall と精度で作る。補助は、全条件の CUDA event 時間で作る。
   - 載せる軸: 精度、速度、VRAM、lookahead。
   - TAQ TRT16 は「TRT16 parity 不合格（2回の修正後も IoU P05 0.975）」として、候補から外す。
   - 再計測でも不適格な条件は「共有負荷下の参考値」とし、負荷の値を付ける。
4. **overlay・記録**: #2636 の2区間の overlay を、MeMOTR TRT16 を含めて更新する。
   - `RESULTS.md`、evidence JSON、Pareto、`TENNIS_SCENE.md` を、最終の値で書き直す。
   - Tennis Scene への接続の見通しも、最終の値で書き直す。時系列モデルを採用する根拠があるかを、精度と速度の両面から書く。
   - 既存の比較と既定の recipe を変えていないことを確認する。
5. テスト・pre-commit・push 前の規約検証を通し、commit・push して、同じ HEAD の CPU CI を起動する。**PR はまだ作らない**（結果を見て親が指示する）。

GPU job の追加は不要なはず。集計で GPU が必要と分かったら、投入せずに理由を書いて返す。

## 返すもの

- MeMOTR TRT16 の全件結果と bootstrap の判定、PT16 との差
- 速度の再計測の表（両方の基準での適格判定、負荷、stage wall、GPU 時間、VRAM）
- Pareto（主と補助）
- Co-DINO の速度の最終値（親が #2702 に知らせる）
- push した HEAD と CI
- PR を作る前に親が判断すべき未解決点
