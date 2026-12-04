E001 を完了しました。固定した v6 validation 11 clip で、mesh 有効 **36,258 / 36,380 player-frame（99.66465%）**、欠落 **122 frame・46区間**を再現しました。全欠落区間、カメラ別残差、135°以上の全22件、P95を決める行を表にしました。 [診断報告](https://github.com/Motoki0705/tennis-lab/blob/0bc1cec7d843ad0b8a50dd12adebf127dd4b0989/outputs/e001/run/report.md)

**次の実験は H002 が第一候補です。** 配置棄却87 frameのうち、再投影で棄却された82 frame・8 clipはすべて、40 pxを超えたカメラが1台だけでした。各frameで別の支持視点が2台以上あり、その残差は最大31.33 pxでした。82 frameをすべて回収できると仮定した場合、mesh 可用率は **+0.22540 pp**、欠落区間は **46→26** です。再配置後の品質と向きへの影響は未測定です。

- **H003** は24 frameすべてが GVHMR 保存区間外でした。16 frameはclip末尾、8 frameは保存区間の間にありました。
- **H001** は6 frame・3 clipでID対応の問題を支持しました。既存の GVHMR 区間内で補間できるのは1 frameでした。両端を観測できた30欠落区間では、公開global IDとT2の元trackletが全件一致しました。
- **H007** は、信頼度0.50を満たす採用2D観測が1台だけの欠落が0件でした。

向きの差が135°以上だったのは **22 / 28,906 frame（0.0761%）**、heading P95 の clip 平均は **17.0039°** でした。前後6 frameに欠落があるものは7件、±π通過があるものは9件。左右交換やターンを支持する証拠は得られず、22件の原因は未確定です。

実行 HEAD は `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989`。CPUジョブは終了コード0、実測150.388秒でした。保存済み配列の読み戻しで全件のキーとP95を照合し、既存テスト17件と合成検査11項目が通過しました。 [実行記録・入力SHA-256](https://github.com/Motoki0705/tennis-lab/blob/0bc1cec7d843ad0b8a50dd12adebf127dd4b0989/outputs/e001/run/provenance.json) · [読み戻し結果](https://github.com/Motoki0705/tennis-lab/blob/0bc1cec7d843ad0b8a50dd12adebf127dd4b0989/outputs/e001/run/readback.json)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}