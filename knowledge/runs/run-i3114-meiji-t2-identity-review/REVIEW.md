# Synchronized four-view review

Use this bundle in a fresh review session. The anonymous ID choices and clothing descriptions are in
`review_bundle.json`. Review the panels for each request and split intervals wherever the selected source
observations support a different player. Use `null` for conflicting or inconclusive evidence.

Each panel has the same source frame numbers across its four camera rows. A supported view has an unmarked
crop on the left and its saved pose on the right. A view without a selected detection shows the full frame.
The manifest gives the selected candidate index, detector row and box for each sample.

Cover every frame in each requested half-open interval `[start_frame, end_frame)`. A decision may also include
neighboring measured frames listed in `reviewable_intervals` if the visual evidence supports a correction.
Give the frame numbers, views and visual cues that justify each interval, including holds. Use only the
materials in this bundle for the decision.
