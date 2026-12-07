# 規則によるボールイベント検出

`detect_scene_events(scene)` は [SceneResult v2以降](../README.md#sceneresult-v2)のボールと人物の配列・有効性maskを使い、
打球（`shot`）、バウンド（`bounce`）、ネット接触（`net`）の候補を返す。
[`rules.detect_ball_events(ball_3d, valid, fps)`](rules.py) は合成軌跡などのボールのみの入力に使う。
どちらもコート座標のメートル単位で判定し、入力の0始まりのframeを保持する。

- バウンドは[既存の高さ極小検出](../../utils/rendering/trajectory_analysis.py)を使い、鉛直速度の負から正への反転を確認する。
- 打球は水平速度の方向または速さの急変を要求する。トス後の加速にも対応する。
  全選手の有効なCOCO17手首とrootまでの距離を調べ、使った部位・距離・クリップ内track IDを記録する。
  選手が遠い（`player_far`）か位置が欠測（`player_unavailable`）の候補には、ボールのみの閾値を適用する。
- ネット接触は[コート定義](../../utils/schema/court.py)のネット面・高さ・幅に従う。
  ネット高以下でのY速度の反射または急減、あるいは白帯近傍での減速と角度変化を求める。
  観測済みの候補では、直前・直後の1 frame間隔の速度差が長い速度窓での変化と同じ向きに
  十分現れていることも確認する。ネットを越えた側の候補は、接触後の1 frameで移動できる
  距離と測位誤差の許容幅から接触位置を絞る。
- 短い欠測は両側の速度から接触を推定し、`spans_ball_gap`、欠測を挟むframe、
  欠測数と外挿の食い違いを記録する。速度の計測区間は連続した実観測に限る。

既定値は [`RuleThresholds`](rules.py) にある。出力するscoreは閾値に対する判定特徴の強さを
0–1へ変換した値で、欠測を挟む候補は減点する。

## 試合内の再構成からイベントを推定する

```bash
.venv/bin/python -m src.tennis_scene.ball_events \
  --match-directory data/tennis_multiview/matches/match_001 \
  --manifest-sha256 "$MANIFEST_SHA256" \
  --output-root outputs --run-id match_001-rule
```

指定したSHA-256に試合のmanifestを照合し、各クリップの `scene.json`
から採用中の再構成とフレーム数、fpsを確認します。`--clip-id match_001/clip_012`
で対象を指定できます。複数を指定する場合はオプションを繰り返します。

`<output-root>/tennis_scene/analyze/rule_ball_events/<run-id>/` 配下に
`predictions/<match_id>/<clip_name>.json` と `progress.json` を保存する。
予測は `ball_event_predictions.v1` で、`inputs.scene_sha256` は `scene.json` のSHA-256、
`method_version` は実行時checkoutのcommitを指す。再現用の実行はコミット済みのコードを使う。
clip単位の入力エラーは `status: failed` と理由を保存して続行する。失敗が残れば終了値は1になる。
進捗には全clip ID、処理状態、閾値、成功分の有効frame数とクラス別イベント数を記録する。
再実行するときは新しいrun IDを指定する。
