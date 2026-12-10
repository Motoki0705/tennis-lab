親のレビュー（#4066 受入条件5について1点不足）:

再判定で上位2候補が Open WebUI（83）と LM Studio（73、机上）になった。受入条件5は「上位2候補を各15分で試せる導入手順」を求めるが、LM Studio の試用手順がない。人間は当初から LM Studio の動画設定（fps・区間）とプラグインの自由度を知りたがっており、GUIでしか確かめられない項目は人間の試用で確かめる必要がある。

依頼:
1. Windows 版 LM Studio 0.4.30 の導入から、WSL2 上の gateway（または現在の要求記録スタブ）へ接続するまでの手順を、人間が15分で終えられる形で書く。
2. 公式 SDK で、送信を gateway の OpenAI 互換 endpoint へ委譲する最小の Generator プラグイン（必要なら Prompt Preprocessor で `[local path]` と条件を整える）を用意する。WSL2 上で型検査・ビルドが通ること、可能なら CLI（`lms`[local path]`outputs/event_vlm/serving/ui-survey/evidence/` に置く（repo にはコミットしない）。
3. 試用チェックリストに、LM Studio で人間が確かめる GUI 項目（MP4 添付の可否、fps・区間の指定、2モデルの横並び、思考の表示、応答への HTML・動画の埋め込み、プラグイン設定の表示、Windows→WSL2 の接続）を加える。
4. #4066 に追記し、E: ミラーを照合する。

範囲と上限: GUI の画面操作はしない。所要の目安は2時間。それを超える見込みになったら、できた範囲で返す。LibreChat の試用手順は残してよい（第3候補の参考）。
