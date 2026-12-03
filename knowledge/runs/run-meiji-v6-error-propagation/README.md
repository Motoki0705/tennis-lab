# 明治 V6 のボールと接触列の誤差伝播

[#3402](https://github.com/Motoki0705/tennis-lab/issues/3402) の本測定は、[C13 の事前登録](../run-i3105-error-propagation-prereg/preregistration.md) と測定前の E1 改訂に従う。

## 照合

C14 の無介入照合では球 NPY 345件、V3 列69本、比較 JSON・打者参照・入力監査の3ハッシュが一致した。C17 の保存済み B 系列19条件は生 JSON のハッシュ、正規化済みの比較と採点、実行に使う B 経路の依存を確認した。

開発の先頭照合は、B 対照3条件の一致後、B1 5 px・seed 42 の C5 セルで停止した。C17 がその前に保存した E 対照3条件分だけ、根拠の `event_stream_ids` の採番値が348ずれていた。照合器を修正し、IDが指すクリップと種類、来歴、イベント列の内容を比較する。停止時に保存された4条件を読み取り専用で照合し、残る7条件はその照合の成功後に実行する。 [停止時の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3402#issuecomment-7375129864)
