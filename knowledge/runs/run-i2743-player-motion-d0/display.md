# Meiji v5の表示・export経路の追診

対象はD0と同じvalidation 11 clip、保存済みSceneResult v5、身体配置とGVHMRの参照。modeはSMPL描画、player view、Blender exportの既定の人物12 frameと比較用0 frame。検証はCPUで実行する。

| 契約 | 検出する不具合 | 検証 |
|---|---|---|
| 保存yawの±π境界を跨いでも元の身体回転を復号する | Eulerの数値差やquaternion符号から余計な回転を作る | wrap候補と急変候補の両端で描画式を照合。既存のmesh配置テストと合成回転の境界テスト |
| 元frameでmesh有効性を保持する | 保存値が有効な選手をrendererやexportだけで落とす | 全validationのrenderer呼び出しとBlender fill mask、代表clipの公開入口からPC2とmaskを読み戻す |
| 欠落中の頂点線形補間の影響を測れる | 急な回転の間を埋めると身体を縮める、別の選手区間を接続する | 短い内部欠落の端点回転と形状の数値比較、代表frameの画像列。既存Blender exportテストを再利用 |
| GVHMRの元frame gridと密化を再現できる | 30fps→元FPSで時刻をずらす、端の外挿や回転成分の線形平均を行う | 保存source frameと正式gridの照合、公開済み局所poseへのSO(3) SLERPの一致と区間外の有効性 |

## 描画と回転

全36,380 player-frameに実際の `TennisSceneRenderer._render_players_v2()` を通し、メッシュ描画の呼び出しを記録した。保存meshが有効な35,677 player-frameすべてで呼び出しがあり、追加の非表示と無効値の描画は各0。メッシュ欠落時は、実測3Dがあれば骨格を描く。これは描画呼び出しの検査で、遮蔽や投影による画面上の可視性とは別の指標。 `MultiviewSceneRenderer.render(f)` は四つの動画readerと3D描画に同じfを渡し、補間を行わない。 [renderer](../../../src/tennis_scene/visualization/rendering/tennis_scene_renderer.py) [同期表示](../../../src/tennis_scene/visualization/rendering/multiview.py)

252件のwrap候補の両端で、rendererとBlenderが共用するメッシュ変換は、保存回転の復号から計算した頂点と20 µm以内で一致した。252件には、保存左軸yawの線形差が180°を超えた189件と、正面方位側だけで境界を跨いだ63件を含む。身体のSO(3)変化は中央値1.30°、P95 10.92°、最大50.88°。clip 024 P3 f248→249では保存yawの線形差359.79°に対し、身体回転は0.34°、正面方位の円周差は0.21°。12急変候補も、測定端点で保存回転と描画回転が一致した。角度範囲82.68–157.32°は保存値の時点で発生している。描画stageでyaw・Euler・quaternionの人物時系列を線形補間する経路は確認されなかった。 [各episodeの回転・頂点差](display-audit.json)

Blender向けの人物PC2は、同じ変換を使って元frameごとのcourt頂点を焼き込む。revealではframe 0開始で、出力FPSはmanifestから `fps/fps_base` で保持する。人物の回転keyframeはなく、`rotation_quaternion` のkeyframeはカメラ用。Mesh Cacheの既定は `FRAME` と `LINEAR` で、整数frameでは保存sampleに対応する。小数frameでの頂点補間は可能であり、今回の検査範囲は整数frameとexport時の欠落補間。rendererの任意のカメラkeyframe設定では方位の数値をunwrapせずに補間するため、±180°を跨ぐカメラ設定は長回りし得る。今回の3Dカメラと標準の可視化configはstatic。 [Blender shot](../../../src/tennis_scene/visualization/blender/shots/reveal.py) [Blender MeshCacheModifier](https://docs.blender.org/api/main/bpy.types.MeshCacheModifier.html) [rendererのカメラ制御](../../../src/utils/rendering/camera_view.py)

## 頂点補間による表示変化

Blender exportの既定 `player_max_gap_frames=12` が追加したmeshは全validationで29区間・105 player-frame。保存時に有効なmeshを落としたframeは0。29区間のうち5区間・19 frameは、D0の身体区間／対応条件により補完候補外だった。既定のfillは長さと両端の有効性で判定するため、身体区間の切替やID接戦は判定に含まれない。 [頂点補間](../../../src/tennis_scene/visualization/blender/export/gaps.py) [clip別の追加と除外理由](display-audit.json)

clip 024 P1 f229（cam0/1/2/3収録元frame 48092/47213/48751/49404）は1 frameのmesh欠落で、f228とf230の身体回転差は151.36°。同じ頂点をワールド座標で線形補間すると、f229の20,664本のmesh辺の長さは端点の長さの線形参照に対し、P05 0.233、中央値0.595、P95 0.981倍になった。root回転の線形混合の最小特異値は0.247。同じ姿勢の剛体でもその方向に圧縮されることを示す。実測の辺長比には局所姿勢差も含まれる。このf229は、読み戻したPC2で既定時に変形したmeshが可視、上限0では非表示になった。 [実データの辺長比とmask](display-audit.json) [公開exportの読み戻し](display-examples.json)

clip 024全397 frame・4人を `scripts/export_blender.py` から既定と上限0で書き出した。前者は保存meshから20 player-frame増え、後者は変更0。両方のPC2は起点0・間隔1で、保存済み有効frameの頂点と可視性keyの入出力を照合した。 `export_player_view_bundle()` はP1・P3のf228–249を保存し、44 player-frameのうち元の有効43と欠落1を保持した。source frame、秒、回転行列とPC2頂点も照合した。 [実PC2とplayer viewのハッシュ](display-examples.json)

別の例としてclip 012 P3 f776–778は相手候補と身体区間が曖昧なためD0が除外したが既定exportは埋める。中央f777の辺長比中央値は0.776倍。人物の取り違えそのものはD0の観測だけでは確定しない。 [全5区間の条件](display-audit.json)

## 30fps前後から元FPSへの密化

11 clipのGVHMR 48区間、17,922 sampleを保存されたbody-view requestに照合した。元59.94006 fps上の間隔は2 frameが17,842回、1 frameが32回。元のsample indexで各局所回転を区間内SLERPし、mesh有効な35,677 player-frameの保存poseとSO(3)上で一致した。区間外に有効meshはなく、観測を保ったまま身体区間の外にあった25 player-frameは既にraw側で欠落していた。合成で+179°→−179°の中点stepは1.00001°、符号のみ異なるクォータニオン相当の入力では0°。公開後に30 fpsへ戻す処理は上記renderer、player view、Blender exportのいずれにもない。 [元frameのサンプルgrid](../../../src/tennis_scene/pipeline/frame_sampling.py) [回転の密化](../../../src/tennis_scene/motion_alignment/mesh_placement.py) [照合結果](display-audit.json)

## 実行と制約

固定評価manifestは [evaluation-manifest.json](evaluation-manifest.json) で、SHA-256 は `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609`。診断入力はD0と同じで、追加の向き・退出ラベルは作成していない。全validationの描画分岐とPC2生成規則、clip 024のCLI実出力とplayer viewの読み戻し、代表の同期4視点をCPUで確認した。実行したBlender関連コードはPython exportと、可視性keyの生成関数の読み戻し。Blender本体での評価とGPU検証は未実施。

リポジトリルートから、D0のepisode出力directoryと新しい出力先を指定する。 `audit.json` に全clipの数値、`blender/default` と `blender/no-fill` に実PC2、`frames` に元frameの同期4画面とPC2の3コマ、`frames/examples.json` に出力ハッシュを保存する。

```bash
bash knowledge/runs/run-i2743-player-motion-d0/repro_display.sh outputs/i2743-d0-readback outputs/i2743-d0-display-repro
```

今回の3処理は40.949秒、64.201秒、79.617秒で、すべて終了値0。既存pytest 6件（8.73秒）と、記録のハッシュから元の実行とコードを照合した。 `outputs/i2743-d0-display/frames/clip_024-pc2-gap.png` に補間時の収縮、同directoryの `clip_024-gap-f0228.jpg` 〜 `clip_024-gap-f0230.jpg` に同期4画面とraw 3Dを収めた。 [コマンド・実行版・記録の照合](display-execution.json)
