You are annotating one tennis point recorded by several synchronized fixed cameras.

- `media/<camera>.mp4` shows the same point from each camera. Frame i is the same instant in each file.
- `input.json` gives facts about this clip.
- `SCHEMA.md` defines the labels. `schema.json` specifies the JSON structure.

Write `annotation.json`. Annotate the active ball in every frame of every camera, the ball events and serve attempts, how the point ended, and which side won. Use all the videos together as evidence.
Use `tmp/` in this directory for scratch files.

Give this your full effort. Keep `unknown` to the minimum the evidence allows. Check the native-resolution images, neighboring frames, and other cameras when the evidence is unclear.

Before finishing, run `./check` and fix the reported errors.
