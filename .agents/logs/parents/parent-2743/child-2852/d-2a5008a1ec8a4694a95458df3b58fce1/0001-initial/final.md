#2852 のD0記録を `codex/parent-2743-issue-2852-primary` に引き継ぎました。検証中のHEADは `97acce604ad13d9db05c8c88af3f92f4f1e91697` です。

- **発生段別の集計** — validation 11 clip・36,380 player-frameを再診断しました。`per-clip.csv`、`player-frames.npz`、区間・窓のSHA-256と、`metrics.json` の集計値が保存記録に一致しました。短い内部欠落の補完候補24区間・86 frameは配置段で棄却されていました。
- **表示・export** — 全clipの表示監査が保存記録と一致しました。rendererの描画呼び出しは35,677件で保存meshの有効数と一致し、Blender既定の頂点補間は29区間・105 frameを追加しました。実PC2とplayer viewの読み戻しを実行中です。
- **固定入力と窓** — 評価manifestと公開v5 manifestのSHA-256が一致しました。人工破損の窓は抽出実装に合わせ、44 frame中26 frameを強い参照の基準として明記しました。
- **注釈なし評価と身体再生成** — 顔による前後判定率87.95%、強い幾何参照との円周差は中央値4.59°、P95 17.45°でした。#2823の共通採点maskも再確認しました。CPU再生成128件の保存meshとの頂点最大差は0.00465 mmでした。受入欄の「63値から69値への再生成」は実経路と食い違います。実測は63値のSMPL-X姿勢からSMPL頂点を得る経路です。親の受入確認では、この保存meshとの誤差を根拠として扱う判断をお願いします。

差分は `knowledge/` の5ファイルです。説明の補正に加え、再現パス検査で解決できなかった同梱スクリプト4本の参照を修正しました。既存pytest 10件が6.60秒で通過し、knowledge検証、再現パス検査、Ruff、shell構文検査も通過しました。

CPUジョブの結果を受け取った後、実行証拠を確定してready PRを作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T050618Z_0b43c8d1ef08_i2852-d0-verify-head"]}}