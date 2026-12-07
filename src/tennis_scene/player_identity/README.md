# 試合内の選手ID

再構成で採用する自動連結は、試合の `scene/player_identity/<links SHA-256>/` に保存します。完成マーカーが採用中のリンクを指します。試合内のシーンを利用するコードは [read_match_identity_sidecars](sidecars.py) で採用中のリンクとレジストリを照合します。シーンの行と配列の契約は [SceneResultの仕様](../README.md#sceneresult-v5) にあります。

独立目視による参照IDは試合の `evaluation/player_identity.json` に置きます。評価から利用するときは、参照が示す追跡成果物と、現在のシーンが採用する追跡成果物の来歴を照合します。 [評価用の試合入力](../evaluation/match.py)

旧公開版の追跡、目視判定、sidecarの再現には当時のコードと手順を使います。 [公開当時の再現記録](https://github.com/Motoki0705/tennis-lab/blob/ab65b57e2addff02e0adb11b799bfb176f476426/knowledge/runs/run-i3114-meiji-t2-identity-review/README.md)
