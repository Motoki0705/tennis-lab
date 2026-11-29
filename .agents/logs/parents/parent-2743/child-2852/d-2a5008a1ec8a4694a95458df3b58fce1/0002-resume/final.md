#2852 を閉じる記録専用のready PRを作成しました。本文の先頭は `Closes #2852` と `Refs #2743` です。 [PR #2865](https://github.com/Motoki0705/tennis-lab/pull/2865)

ブランチは `codex/parent-2743-issue-2852-primary`、検証済みHEADは `97acce604ad13d9db05c8c88af3f92f4f1e91697` です。

- **発生段別の集計** — validation 11 clip・36,380 player-frameを再診断し、診断表・CSV・区間・窓のSHA-256と集計値が保存記録に一致しました。短い内部欠落の補完候補24区間・86 frameは配置段で棄却されていました。
- **表示・export** — rendererのmesh描画呼び出し35,677件が保存meshの有効数と一致しました。Blender既定の頂点補間は29区間・105 frameを埋め、clip 024の代表例では辺長中央値が端点基準の59.5%に縮みました。実PC2 8本、player view、元FPSへの姿勢補間も照合しました。
- **固定入力と窓** — 評価manifestと公開v5 manifestのSHA-256が一致しました。人工破損用672窓の抽出規則とハッシュを記録し、強い参照を持つ窓の判定が44 frame中26 frameであることを明記しました。
- **注釈なし評価と身体再生成** — 顔による前後判定率は87.95%、強い幾何参照との円周差は中央値4.59°、P95 17.45°でした。#2823の共通採点maskも再確認しました。CPU再生成128件の保存meshとの頂点最大差は0.00465 mmでした。受入欄の「63値から69値への再生成」と実経路にはずれがあります。実測したのは63値のSMPL-X姿勢からSMPL頂点を得る経路です。親の受入確認では、この保存meshとの誤差を根拠として扱う判断をお願いします。

窓の丸め条件、共通採点mask、raw exportの方針、身体表現の説明を補正し、`repro.sh` の同梱スクリプト参照を修正しました。現HEADでのCPU再実行は165.375秒で終了値0、既存pytestは10件通過、knowledge検証と再現パス検査も通過しました。 [実行証拠](https://github.com/Motoki0705/tennis-lab/pull/2865#実行証拠)

CIの登録を確認しました。CI結果の確認、新PRのmerge、旧 #2836 の整理は親に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}