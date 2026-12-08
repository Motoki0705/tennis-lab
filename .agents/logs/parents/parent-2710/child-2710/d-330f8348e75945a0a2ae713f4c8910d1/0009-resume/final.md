S2の残り本番費用は **2.67〜4.01 GPU時間**の試算です。計測した密度での中央値は3.01時間で、暫定配分1.5時間を超えます。32視点QAの準備学習と1,024枚生成は予算判断待ちです。失敗を含む累計占有は **351.53秒（0.09765 GPU時間）** です。

独立計測では幾何0.126秒／更新、材質0.679秒／更新、64方向bake 8.63秒、キャッシュ再利用時の描画0.196秒／枚でした。同じcheckpointでbakeをやり直すと、約1,391万本中13,808本のvisibilityが変わりました。BVHの境界更新に同期を追加し、再ビルドを登録しました。 [修正したfork](https://github.com/Motoki0705/Relightable3DGaussian/commit/f8bb9c00bb7cafe96cf3b76fa71ad4938be5443f)

[Draft PR #3231](https://github.com/Motoki0705/tennis-lab/pull/3231) に計測と予算判断を追記しました。証拠ファイルを含むローカルHEADは `55eb42574e9aa6f011f35c3e53190d28b3790be4` で、prepushの結果待ちです。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T055423Z_b1bef73ca697_i2710-r3dg-bvh-publication-build","20261202T055609Z_1eba9c088ee4_i2710-r3dg-benchmark-prepush"]}}