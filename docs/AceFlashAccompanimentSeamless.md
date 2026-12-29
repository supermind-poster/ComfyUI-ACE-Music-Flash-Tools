# Accompaniment: `generation = seamless` / `chunked_seamless`

`seamless`: one growing ABC score (optional anchor bars per segment), one continuous
music-token stream, one DiT render with segment captions blended over time. 4/4 only.
Segments, tension, transition and mix settings work as in the other modes;
`blend_strength` is not used. `window`: the anticipation modes finish the caption blend by the boundary.

`chunked_seamless`: each segment keeps its own ABC fragment and music codes (distinct
moods), but every boundary gets an auto-generated 2-bar transition bridge. The bridge
is centered on the boundary and rendered by both neighbouring segments over the same
interval (previous segment's tail + next segment's head); the next segment's head codes
inherit the previous segment's outgoing bridge codes, so the two renders overlap exactly
on the bridge, then one weld pass melts the joins.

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

`### N` opens segment N; `### end` closes the piece. Manual anchors keep priority over
`auto_anchors` (the LM only fills missing boundaries) and over `Create Anchors` fragments.
`Create Anchors` transcribes recorded/loaded fragments with SheetSage2 or writes LM
bridges for empty anchors.

Code generation for all Accompaniment modes masks ACE's STOP/EOS rows during the music
stage, so long scores/anchors cannot end the token stream early; every segment gets the
exact number of frames its timeline expects. Example: `example_workflows/accompaniment_seamless.json`.
