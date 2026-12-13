# ACE Music Flash Replace Lyrics

![AceFlashReplaceLyrics](../assets/AceFlashReplaceLyrics.png)

Replaces the sung words of an already-generated song without touching its
music tokens. The conditioning carries lyrics as a separate embedding next to
the audio codes, so new lyrics are encoded with the lyrics tower and swapped
in; melody, rhythm, arrangement and the prompt conditioning stay identical.

## Inputs

| Input | Type | Notes |
|---|---|---|
| `clip` | CLIP | ACE Music Flash text encoder (used for its lyrics tower/tokenizer) |
| `source` | CONDITIONING | Conditioning from Generate Music |
| `lyrics` | STRING | The NEW lyrics (keep line lengths close to the originals) |
| `plan` (optional) | STRING | Only its `language:` line is read (if no `language` override) |
| `language` (optional) | STRING | Language code override (`en`, `ru`, `ja`, ...); empty = plan language, else `en` (`zxx` when the new lyrics are instrumental) |

## Outputs

- `conditioning` — copy of the source with the `lyrics` embedding replaced; prompt tensor and `audio_codes` are untouched
- `seconds` — song length from the (unchanged) codes

Used in `word_replace.json`. Because only the DiT text conditioning changes,
very different word counts can rush or drag syllables — keep the new text
close in line count/length to the original.
