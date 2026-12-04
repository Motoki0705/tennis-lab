## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

対象HEADのKnowledge library CIが成功した。宣言した後続作業を行う。
Knowledge libraryの成功証拠をPR #3466のHEADと照合し、完了を報告する

{
  "kind": "ci",
  "pr": 3466,
  "head": "ef21cbd53de3c04db168adebdeae21eccf6064ae",
  "status": "success",
  "reasons": [],
  "workflow": "Knowledge library",
  "base_sha": "c1adfcfa5562b6779f7c44f6b7576611f65f51b0",
  "merge_sha": "cbebb8103ad82fe2f9962df66d8861cbc54c3729",
  "run": {
    "id": 47241422160,
    "run_attempt": 1,
    "status": "completed",
    "conclusion": "success"
  },
  "verified_base_sha": "c1adfcfa5562b6779f7c44f6b7576611f65f51b0",
  "verified_merge_sha": "cbebb8103ad82fe2f9962df66d8861cbc54c3729",
  "observed_main_sha": "3b9d4d1c09ba783818f20dca3f3c63712d9338e7"
}
