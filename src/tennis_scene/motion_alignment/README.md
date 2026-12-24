# COCO17によるGVHMRの時系列配置

標準Tennis Sceneは、関節姿勢を固定して、三角測量COCO17へ各frameの位置・yawを合わせます。
全区間共通の相似変換と関節姿勢の最適化は提供しません。身体の形状は人物内で共通、
スケールは対応骨長比の中央値から人物の全有効区間を使って一度だけ推定します。

## 入力・目的関数

`temporal.py`は、コート方向へ回転済み・COCO左右hip中心を原点とした17点、
同じ人物・frameの三角測量点と品質重みを受け取ります。body pose、betas、roll/pitchは
最適化しません。scaleを`s`、yaw補正を`psi_t`、hip中心位置を`q_t`とし、
`J_t = s * Rz(psi_t) @ J_source_t + q_t`を推定します。

17点の3Dベクトル距離にはpseudo-Huber損失を使い、支持区間の`weights.sum()`で正規化します。
位置と向きの加速度はnative FPSで時間単位を変換します。有効triplet数は連続支持区間の
`T−2`で、位置項はさらに3成分で割ります。解析的な疎Jacobianを用いるfloat64 CPU最小二乗です。

配置設定は`player_reconstruction.placement`に指定します。共通設定は`configs/pipeline.yaml`、
GVHMRを使うレシピの既定は[`configs/body_placement/gvhmr.yaml`](../configs/body_placement/gvhmr.yaml)から読み込みます。
この節の設定は`body_placement`の実行識別に反映します。
`data_sigma_m`、加速度のsigmaと各時間項の係数が目的関数、`min_joints`がframe支持、
`min_scale_pairs`とscale上下限が体格推定を制御します。
再投影の閾値と重みsigmaは1920×1080を基準とし、画像対角長の比で変換します。

使用するのは三角測量で採用された2視点以上のjointです。confidence平均を
`1+(reprojection_rms/sigma)^2`で割り、顔5点は0.5倍します。高さ[-0.25,3.5)m、
設定した再投影RMS以内の点だけを使います。confidenceは校正済み確率ではありません。
hips自体が欠けても、他の十分な17点から位置・yawが観測可能なら配置できます。

## 向きの時間項

位置項の`temporal_weight`を0.05に揃え、`orientation_mode`と`orientation_weight`で以下を切り替えます。
`orientation_weight: null`は、向きの項を使う場合に従来どおり`temporal_weight`を参照します。
独立の係数を指定する場合は有限の正値を指定します。`off`では`orientation_weight: null`を指定します。

| 比較 | `orientation_mode` | `orientation_weight` |
| --- | --- | --- |
| B0（既定） | `correction_yaw` | `null`（0.05） |
| B1 | `off` | `null`（向き項なし） |
| B2 | `correction_yaw` | `0.20` |
| R1 | `final_rotation` | `0.05` |
| R2 | `final_rotation` | `0.20` |

`correction_yaw`はunwrapした補正角の二階差分を使います。`final_rotation`では
`R[t] = Rz(psi[t]) @ R_source[t]`を使い、`Log(R[t+1] @ R[t].T)`の回転ベクトルを
`dt`で割ってコート基底の角速度を得ます。その差を再度`dt`で割った角加速度の二乗ノルムを、
tripletで平均し、`yaw_acceleration_sigma`の二乗で割ります。初期値と変数`q, psi`は全条件で共通です。

カメラ回転の許容範囲は`PinholeCamera`が検査します。回転項と回転診断では、受理済みのカメラと
身体回転の積を特異値分解し、極分解の回転因子`U @ Vt`を使います。合成後の直交誤差には
別の許容値を設けません。この射影は関節・hip offset・meshを変換するカメラ行列に影響しません。
補正yawと位置の目的関数は回転診断に依存しません。回転が利用できない場合は回転診断をnullにします。

SO(3)の主値対数は四元数経由で計算します。解析Jacobianは逆左・右Jacobianを用い、角度0付近では
テイラー展開を使います。πでは軸の符号に曖昧さがあり、Jacobianは選択された枝上の値です。
πから1度以内の相対回転も目的関数に含め、初期値と各全区間solveの終点で件数を記録します。
[Solà et al., Appendix B-C](https://arxiv.org/abs/1812.01537v9)

## ソルバ方式

| 比較 | `solver_method` | `max_nfev` | 実行順 |
| --- | --- | --- | --- |
| S0 | `whole` | 200 | 全支持区間のsolve |
| S1（既定） | `whole` | 800 | 全支持区間のsolve |
| S2 | `window_then_whole` | 200 | 短窓で初期化し、全支持区間のsolveで仕上げ |
| S3 | `whole_then_window` | 200 | 全支持区間をsolveし、失敗時に同じProcrustes初期値からS2を1回実行 |

S2は`window_seconds=2.0`、`window_overlap_seconds=0.5`をnative frameに丸め、
`window_max_nfev=200`を各窓に適用します。共有する`q, psi`系列を前向きと後向きに1回ずつ
更新し、折返しの窓は1回解きます。窓外の状態を固定し、前後最大2frameを含めて
窓境界をまたぐtripletを評価します。全支持区間の分母で正規化し、有限かつ局所costが下がった更新を
初期化に使います。最終の全区間solveが収束したときだけ配置を採用します。

## 欠測と連続性

有効点不足、yawの幾何的退化、身体復元区間の切れ目で時間方向の最適化を分割します。
body poseの元frameへのSO(3)補間は、対応が確定した同一GVHMR区間内で行います。

身体スケールの根拠不足・範囲外はその人物の配置を棄却します。ソルバ失敗は区間単位で
棄却します。`body_placement` metadataへ人物別scale、骨長支持数、区間・収束診断・
理由別frame数を保存し、`player_rejection_code`とv2 validity maskへ伝えます。
欠測コード101〜105の定義は`PlacementRejection`です。既存の無身体=1、速度棄却=6も維持します。

`diagnostics.players.<id>.intervals[].solver`には成功・失敗ともに初期・最終cost、joint支持数の
ヒストグラム、実効分母と係数、停止許容値を格納します。`attempts[].final_solve`に全区間の
SciPy status、message、optimality、非有限フラグ、nfev/njevを記録します。全区間の最終回転の
角加速度はコート鉛直成分と水平成分のRMS（rad/s²）を保存します。
窓の結果は`windows`に記録します。窓とhaloの範囲は支持区間先頭からのoffsetで、終点は排他的です。
`boundary`には窓境界をまたぐtripletの正規化済みcostを、初期・短窓更新後・仕上げ後の各段階で
一度ずつ数えて保存します。

`work`には再試行を含むwall time、評価回数、`Σ(評価対象frame数 × nfev)`を保存します。
窓の評価対象frame数にはhaloを含みます。`solve_residual_values`は各solveで評価した残差要素数で、
各solveの初期cost評価を含みます。`diagnostic_residual_values`には追加の全区間初期cost評価と、
境界costを抽出するために評価した全時間残差を含みます。同一作業量の対照では両者の合計
`work.residual_values`を使います。
最終系列に既存のroot速度、heading、mesh再投影判定を適用し、区間内の有効frame数を`validity`に保存します。
mesh再投影判定は両肩と両腰のinlierで測ります。どの視点にもこのinlierがないframeは測定できないため、
rootの配置を残してmeshを無効にし、`mesh_torso_unobserved_frames`にframe番号を保存します。
3D姿勢に使った関節が2D観測の採用条件（画像内、`person_observations.visibility_threshold`以上）を満たさない場合は、
比べる画素がないためエラーで停止します。

### GVHMRの欠測と向きの補正

GVHMRを使うパイプラインは、`player_reconstruction.placement`に次の既定を持ちます。

- `exclude_single_outlier_view: true` は、胴体を支持する3視点以上のうち1視点だけが再投影の閾値を超えた場合、
  その視点をmesh判定から外します。通常の判定で採用されたmeshを前後8 frame
  （`outlier_view_heading_window_frames`）から探し、推定したheadingとの差が45°
  （`outlier_view_heading_max_deg`）以内のframeを採用します。
- `gvhmr_boundary_hold: fixed_endpoint` は、隣接するGVHMR区間が一意で、観測の支持がある区間外の1 frameを配置します。
  端点の姿勢と形状を使い、人物のscaleと端点側の配置を固定して位置・yawを求めます。
- `gvhmr_flip_refit_seed_deg: 90` と `gvhmr_flip_refit_grow_deg: 90` は、補正yawの絶対値で局所再配置の区間を選びます。
  元のGVHMR自体が大きく旋回する区間を除き、前後の配置を固定します。補正yawの絶対値が
  `gvhmr_flip_refit_max_deg: 45` を超えた分に `gvhmr_flip_refit_sigma_deg: 10` の罰則をかけ、
  区間の全frameがゲートを通った場合に反映します。

保存済みバッチの再構成では、バッチに記録された設定を読み込みます。

## SMPLとrendererの境界

`mesh_placement.py`はincam meshをroot中心のcanonical posed verticesへ変換します。
fitの原点はCOCO hip中心ですが、SceneResultの`player_position`はSMPL joint0です。
両者のoffsetにもscaleとyaw補正をかけ、`vertices_local`へ同じscaleを適用します。
`global_orient`は既存renderer式に整合する回転へ変換し、原姿勢の傾きを保持します。
3D関節・mesh・SMPL rootが同一の変換を受けるため、位置の二重加算はありません。

[`trace_player_placement`](../pipeline/components/body/reconstruction.py)は人物1人分の`u_t`・`J_src`・三角測量点・
重み・フィット結果を`PlacementTrace`として返します。`world = q_t + s·Rz(ψ_t)·u_t`は
本番の`place_canonical_body(...).vertices_court`と一致し、無効frameは補間しません。
三角測量の欠測関節は`target_joints`でNaN、`target_weights`で0として表し、重みのないNaNを
座標として扱いません。
`reconstruct_player_bodies`の`trace_sink`には、GVHMRの保存区間上で採用した局所再配置を反映した
読み取り専用のsnapshotを渡します。区間外の保持は配置の診断に記録します。

SceneResultのvalidity・archive契約は[tennis_scene README](../README.md)を参照してください。
固定 Meiji V6 の保存済み scene component descriptor に含まれる `gvhmr_aligned_*` は型付き読込に必要です。
床接地・非貫通・関節IKはこの配置の目的関数には含めません。

## 保存済みデータでの確認

`tests/benchmarks/coco17_placement.py`は、保存した三角測量・GVHMRの固定bundleから
本番fitterとmesh/renderer境界をCPUで再検証します。ニューラル推論や学習は行いません。
`--repo`にSMPL-X資産を持つrepo、`--inputs`に`triangulation.npz`、
`scene_observations.metadata.json`、`cam1.gvhmr.npz`、`cam2.gvhmr.npz`を持つ
Meiji比較bundle、`--output`に別の出力先を指定します。入力SHAと数値診断を保存します。
