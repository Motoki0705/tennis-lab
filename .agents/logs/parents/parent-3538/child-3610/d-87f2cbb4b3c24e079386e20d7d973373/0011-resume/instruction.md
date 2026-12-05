## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

対象HEADのPython CIが成功した。宣言した後続作業を行う。
同じHEADの全CIチェックと390pxのフォーカス復帰テストの結果を照合し、PRに記録する

{
  "kind": "ci",
  "pr": 3632,
  "head": "bfa8052ef29925e0d74208d40dd231c3f4cb8162",
  "status": "success",
  "reasons": []
}
