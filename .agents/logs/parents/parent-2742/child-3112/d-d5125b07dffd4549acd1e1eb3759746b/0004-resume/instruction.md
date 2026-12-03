## parent CLI が確認した待機結果

対象HEADのPython CIが成功した。宣言した後続作業を行う。
PR CIの結果を対象HEADと照合し、#3112の検証結果を親へ報告する
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "ci",
  "pr": 3124,
  "head": "3d8bf0b6a57875e09da4aefc4abfe7ace7649e87",
  "status": "success",
  "reasons": []
}
