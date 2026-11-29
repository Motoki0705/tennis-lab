# #2743 ターン1（再開）: D0 の範囲変更

前回の指示（D0 原因診断・評価manifest・注釈なし評価の実現性）は、開始直後に親が止めた。理由と変更点は次のとおり。前回の指示のうち、以下で変更しない部分（v5を使う、手動注釈を作らない、testを見ない、既存ファイルを変更しない、knowledge配下に置く、local_jobsで長時間処理を起動する、静かなフォールバック禁止）はそのまま有効。

## 理由: 親 #2742 との分担

親 #2742（body_placementの配置・refit方式比較）が、次の部品を**共通部品として先に作り、draft PRを出す**。#2743はこれを作らない。

- 保存済みキャッシュ（multiview_scene_inputs・body_view_selection・gvhmr）からのbody_placement CPU replay
- 回転のstage trace（R_source / psi / R_final、court z成分と水平成分の角速度・角加速度）
- 誤反転候補の自動抽出と、coverage・回復/悪化の集計

境界: #2742 は body_placement の内部（`temporal.py` / `mesh_placement.py` / `pipeline.yaml` のplacement設定・solver）を変える。#2743 は scene_assembly 以降の後段（新しい player_motion_refinement、RefinedPlayerMotion、renderer/Blender exportのraw/refined明示選択、標準pipelineへのコンポーネント追加）だけを変える。

## このターンでやること（前回の1〜7を次に置き換える）

1. **固定入力**（前回の1のまま）: v5 manifestからtrain/val/testを固定した評価manifest案。代表診断はvalidationから最大6 clip。
2. **向きの急変の扱い**: solverのreplay・汎用の回転traceは作らない。保存済みのSceneResult/body_placement成果物に**既にある値だけ**から、最終headingの急変区間の検出と、①±π境界[local path] ②推定の誤反転 ③人物/座標/身体区間の切替 ④実ターンへの粗い分類を行う（後段のheading後処理の対象がどれだけあるかを見積もるため）。R_source/psiの分離が保存値から得られなければ、その旨を報告し、#2742のtraceを待つ前提にする。表現・座標のバグを見つけたら報告する。
3. **人物消失の段階別診断（重点）**: 消失をIssueの①検出候補不足 ②ID対応失敗 ③三角測量不足 ④身体復元不足 ⑤配置・速度・再投影棄却 ⑥出力/表示条件に分類し、clip別・原因別に件数・継続時間・欠落長の分布を出す。C1/C2の対象（同一IDの内部欠落で、`Nmax = round(0.20 * fps)` frame以内）が何件・何frameあるか、0.50秒での感度も出す。v5の選手同一性注釈で、前後の同一IDを確かめられる割合も出す。
4. **注釈なし評価の実現性（重点）**: 三角測量COCO17から前後を区別する幾何参照headingが算出できるframeの割合、顔keypointで前後を決められる割合、最終headingとの差の分布、ViTPoseの左右取り違えの影響を調べる。人工破損（headingスパイク・180度誤仮説・heading/pose/人物状態の欠落 1/3/6/12/30 frame）を注入できる高品質区間の抽出規則と件数を示す。#2742の誤反転候補集計と共通化できる指標の切り出し方も提案する。
5. **身体表現の確認**（前回の5のまま）: `body_pose` 63値、SMPL/SMPL-X、joint mapping、topology、固定betas/scaleでCPUからmesh/jointsを再生成できるか。
6. **コスト**（前回の6のまま）。
7. **設計案**: player_motion_refinementの入力（raw SceneResult・body成果物・#2742のtraceを受ける場合のIF）、RefinedPlayerMotionの保存形式とroot/heading/pose別の出所、比較入口、標準pipelineへの組込位置、renderer/Blender exportのraw/refined必須選択の改修点を、既存のファイル・関数で示す。B1（後段の誤反転判定）は、#2742の「曖昧区間での複数候補の時間的な解選択」と目的が近いので、後段で必要かを根拠付きで書く。#2742・#2756（PR #2803・#2798）との衝突点を明記する。

## 返すもの

前回の「返すもの」と同じ。加えて、#2742のtraceに求める出力項目（player-frame単位の値・mask・ID）の一覧を書く。
