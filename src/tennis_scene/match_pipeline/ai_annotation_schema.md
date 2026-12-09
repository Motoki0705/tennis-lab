# Tennis point annotation

Use zero-based original frame indices. Write evidence, reasons, rationale and notes in English. Use camera IDs and frame numbers when describing evidence.

## Ball

For each camera, include frames `0` through `num_frames - 1` exactly once in order. Mark the center of the ball in play in native pixels `[x, y]`, with the top-left pixel at `[0, 0]`.

| State | Meaning |
| --- | --- |
| `observed` | The ball is directly visible in this image. |
| `interpolated` | The position is interpolated between observed frames from this camera. |
| `estimated` | Motion or another camera supports an estimate even though the ball is hidden here. |
| `out_of_frame` | The active ball is outside this camera's image. |
| `no_active_ball` | There is no ball in play at this instant. |
| `unknown` | The evidence cannot resolve the state or position. |

Give an in-image `xy` for the first three states and `null` for the last three.

## Events

Choose a `reference_camera` for all `near` and `far` hints. These refer to the court end closer to or farther from that camera. A shot's `player_hint` is the hitter's end, or `null` if unclear.

Label contact frames. Choose one subtype for each event.

- `shot` covers `serve_overhead`, `serve_underhand`, `groundstroke_forehand`, `groundstroke_backhand`, `volley_forehand`, `volley_backhand`, `volley_center` (volley with unclear stroke side), and `smash` (a rally overhead).
- `bounce` has subtype `bounce`. Record relevant court bounces, including out bounces used to decide the point.
- `net` covers `service_let` for a replayed serve, `net_in` for contact followed by a playable ball, and `net_fault` when the tape stops the ball or causes a fault.
- `unknown` has subtype `unknown` when the event is visible but its type cannot be decided.

Use unique IDs for events and exclusions. `in_point` includes service attempts and deciding contacts. Put warmup, ball collection, and other non-point contacts in `excluded_events` with the reason. For a period where events cannot be labeled, give inclusive `start` and `end` in `unlabelable`. Use `frame_uncertainty` for the estimated frame error and `status` for the confidence in the event. Leave `notes` empty if no extra evidence is needed.

## Serve and outcome

List serve attempts in time order. A let repeats the serve number and increments `replay_index`. After a first fault, the second serve starts at replay index `0`. An in serve or second fault ends the sequence. Use `null` for both number and replay index if the position in the sequence is unknown, and link distinct serve event IDs when possible. Give `fault_cause` only for a fault.

Choose `net_error`, `out_long`, `out_wide`, `out_both`, `double_fault`, `unreturned`, `other`, or `unknown`. Give `cause_detail` for `unreturned` (`serve_ace` or `rally_untouched`) or `other` (short `snake_case`). Give `undetermined_reason` only for `unknown`. The `deciding_contact_event_id` is the decisive shot and `terminal_event_id` is the event that ends the point, if labeled. Its frame must match `terminal_frame`. Use `null` where the evidence is insufficient.

Give `winner` as `server`, `receiver`, or `null`. Give `winner_end` as `near`, `far`, or `null`. When a serve identifies the server's end, these two estimates must agree with it. Cite the relevant cameras and frames in `evidence`.
