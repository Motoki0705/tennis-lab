#2743のD0調査を完了しました。**0.20秒以内で補完候補に残った24区間・86 frameは、すべて身体配置段の棄却でした。** うち81 frameはroot・headingが有効で、胴体の再投影残差が40 pxを超えていました。0.50秒に広げても候補は増えませんでした。後段の誤反転判定 **B1は保留**を提案します。

### 固定入力と消失の診断

meiji_4cam `multiview-v5` の47/11/11 splitと、4カメラのFPS・収録元frame・入力ハッシュを固定しました。身体配置とGVHMRの参照はv3と69/69件一致しました。診断はvalidation全11 clip、36,380 player-frameです。testは固定用メタデータのみ参照しました。

- v5 manifest SHA-256 `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7`
- 評価manifest案 SHA-256 `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609`。[評価manifest](https://github.com/Motoki0705/tennis-lab/blob/5259e16a97c0e209626f2d9fe33bee37f94cf7e1/knowledge/runs/run-i2743-player-motion-d0/evaluation-manifest.json)

| 消失の発生段 | 原因区間 | frame | 秒 |
|---|---:|---:|---:|
| 検出候補不足を支持 | 0 | 0 | 0 |
| ID対応の問題を支持 | 7 | 16 | 0.267 |
| 三角測量の支持不足 | 2 | 5 | 0.083 |
| GVHMR身体区間の対象外 | 25 | 25 | 0.417 |
| 身体配置の棄却 | 24 | 86 | 1.435 |
| SceneResult公開時の欠落 | 0 | 0 | 0 |
| 上流の原因未確定 | 2 | 571 | 9.526 |

全体では47連続欠落・703 frameでした。29内部欠落の両端はすべてv5で同一IDでした。区間境界や対応の曖昧性を除くと24件が残り、全件補完できた場合のメッシュ可用率増分は最大 **0.236ポイント**です。原因未確定の571 frameはclip 022・029の長い端欠落で、保存データからは退出・検出・対応を分離できません。 [11 clip別の集計](https://github.com/Motoki0705/tennis-lab/blob/5259e16a97c0e209626f2d9fe33bee37f94cf7e1/knowledge/runs/run-i2743-player-motion-d0/per-clip.csv) [原因別の欠落長分布](https://github.com/Motoki0705/tennis-lab/blob/5259e16a97c0e209626f2d9fe33bee37f94cf7e1/knowledge/runs/run-i2743-player-motion-d0/metrics.json)

### 向きと注釈なし評価

保存yawはSMPLの左軸（+X）の方位です。描画回転から正面（+Z）を復元して比較しました。±π境界252件と物理的な急変候補12件を検出しました。12件はすべて強い幾何参照が両端に揃わず、誤反転・実ターン・区間切替の判定を保留しました。正面の水平投影が小さく、headingを欠測としたメッシュ有効frameも7件ありました。

幾何参照は体幹の無向軸が **94.87%**、顔で前後を決められたframeが **87.95%**、強い支持が **78.45%**。強い共通点での最終headingとの差は中央値 **4.59°**、P95 **17.45°**でした。顔で符号を決める方式は合成の左右一括交換で同じ正面を返しました。実データで左右交換疑いを除いたP95は17.43°です。参照には身体配置と共通の観測を使うため、独立GTとしての精度や実際の左右誤ラベル率は未確定です。人工破損用には672窓を抽出し、うち554窓で強いheading支持の条件を満たしました。 [診断と抽出規則](https://github.com/Motoki0705/tennis-lab/blob/5259e16a97c0e209626f2d9fe33bee37f94cf7e1/knowledge/runs/run-i2743-player-motion-d0/README.md)

- **短い消失**　clip 033 P5、f364–371。f367のcam0/1/2/3収録元frameは60897/60018/61557/62210。4視点に採用rowがあり、残差49.78 pxでmeshが棄却されました。 [同期4視点](https://github.com/Motoki0705/tennis-lab/blob/5259e16a97c0e209626f2d9fe33bee37f94cf7e1/outputs/i2743-d0-validation/review/mesh_gap_reappearance-clip_033-p5.jpg)
- **判定不能の急変**　clip 012 P3、f781→787で正面が157.49°変化。f787の収録元frameは29076/28197/29736/30389。cam2の採用rowが復帰し、終点にID接戦があります。 [同期4視点](https://github.com/Motoki0705/tennis-lab/blob/5259e16a97c0e209626f2d9fe33bee37f94cf7e1/outputs/i2743-d0-validation/review/reversal_or_unresolved-clip_012-p3.jpg)
- **正常ターンの比較窓**　clip 023 P6、f1333–1352。4視点支持で幾何参照が約110°、描画の正面が約93°旋回しました。静止・横移動・打球・境界を含め、代表窓は6 clipに収めました。 [元frame・視点・観測row](https://github.com/Motoki0705/tennis-lab/blob/5259e16a97c0e209626f2d9fe33bee37f94cf7e1/knowledge/runs/run-i2743-player-motion-d0/windows.json)

### 身体表現・計算量・設計

v5のGVHMRとarchiveは63値、ネイティブSMPLは69値です。固定betas・scaleでclip 024の4人・128 frameをCPU再生成し、SMPL-Xから変換したSMPL頂点の最大差は **0.00465 mm**、mesh回帰と高速COCO17経路の最大差は **0.332 mm**でした。全validation診断は初回141秒、再実行116秒。E0〜E6の入力を毎回読み直す見積もりは約48〜61分、共通入力を再利用する場合は約4分です。人工破損の身体再生成は最大3構成で約13分の見積もりです。A2・C2の処理時間と動画描画は未計測です。 [CPU再生成記録](https://github.com/Motoki0705/tennis-lab/blob/5259e16a97c0e209626f2d9fe33bee37f94cf7e1/knowledge/runs/run-i2743-player-motion-d0/body-geometry.json)

`RefinedPlayerMotion`を標準pipelineのraw scene後段で別保存し、root・heading・poseごとにvalidityと出所を持たせ、rendererとBlender exportで`raw|refined`を必須にする設計を記録しました。`R_source`・`psi`の分離と上流の仮説選択は#2742のdraftを利用し、共通の採点maskで残る誤反転を確認できた場合にB1を比較します。traceに求めるplayer-frameキー・mask・ID・候補選択根拠と、#2756の人物型移設・設定分割との衝突箇所も記載しました。 [設計案](https://github.com/Motoki0705/tennis-lab/blob/5259e16a97c0e209626f2d9fe33bee37f94cf7e1/knowledge/runs/run-i2743-player-motion-d0/design.md) [#2742 draft #2823](https://github.com/Motoki0705/tennis-lab/pull/2823) [#2756のPR #2803](https://github.com/Motoki0705/tennis-lab/pull/2803) [PR #2798](https://github.com/Motoki0705/tennis-lab/pull/2798)

再実行で評価manifest・全player-frame表・代表窓のハッシュが一致しました。合成check 7項目、既存pytest 7件、Ruff、knowledge検証が通過しました。pre-commitの既定hookはknowledge配下が対象外です。E0〜E6、人工破損の注入、LOVO、refined表示は後続工程です。

`codex/parent-2743-issue-2743-primary` にコミット済み。HEAD `5259e16a97c0e209626f2d9fe33bee37f94cf7e1`。差分はknowledgeの診断記録のみで、PRは未作成です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}