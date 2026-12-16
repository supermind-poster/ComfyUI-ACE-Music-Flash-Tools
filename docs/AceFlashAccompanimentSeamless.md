# Accompaniment: `generation = seamless` (experimental)

One growing ABC score (optional anchor bars per segment), one continuous music-token
stream, one DiT render with segment captions blended over time. 4/4 only. Segments, tension, transition and mix settings work as in the other modes;
`blend_strength` is not used. `window`: the anticipation modes finish the caption blend by the boundary. Not yet tested with real weights.

Anchors (`anchors` input), L:1/16, so a full bar adds up to 16:

    ### 2
    V: Vocal
    "F"z16|z16|
    V: Ins
    F,4A,4C4A,4|G,4B,4D4B,4|
    ### end
    V: Vocal
    "Dm"z16|
    V: Ins
    D,16|

`### N` opens segment N; `### end` closes the piece. Segments without anchors are
written freely. Example: `example_workflows/accompaniment_seamless.json`.
