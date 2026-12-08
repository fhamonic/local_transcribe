# Word times after a pause removed by VAD: a fix for whisper_words, for sniff_machine

2026-12-08. For whoever maintains sniff_machine's transcription code (a person, or an agent working in that
repository). It concerns `whisper_words()` in `helpers/whisper_client.py`, which this project ported to
`core/src/local_transcribe/transcript.py`; the port now carries the fix. Everything shown comes from public audio
(jfk and generated silence); a 12-minute French recording and the stored transcriptions contributed counts only.

## Summary

- **Words just after a pause that VAD removed can land inside that pause, early by up to the pause's length.**
  `whisper_words()` moves each DTW time by the offset of its own segment, which is taken at the word's Whisper token
  time. Whisper's token times often fall before the pause while the DTW times fall after it. In that case the word
  takes the offset of the speech before the pause.
- **Word ends are worse.** The end takes the offset at the segment end, which whisper.cpp maps from the next word's
  token time. So the last word before a removed pause can end after it. In the reproduction below, one word ends
  27 s after it starts.
- **On the 1087 stored transcriptions,** the fix moves the starts of 21,264 words by more than 2 s and of 1,105 by
  more than 10 s. 1030 transcriptions have at least one start moved by more than 2 s. The largest move is 153.7 s
  (section 5).
- **The fix** (section 4) looks up each DTW time's offset among the segment starts on both sides of that time, not
  at the word's own token time. The end keeps the start's offset. On 79 minutes of public test audio, starts more
  than 0.5 s away from whisper.cpp's own map fall from 515 words to 40 of 3242. On a 12-minute French recording
  (real speech, 110 joins), they fall from 39 to 6 of 1957, and starts more than 2 s off from 11 to 0. The error is
  reduced, not removed.
- **What to change in sniff_machine** (section 6): port the lookup and the end rule, and skip whitespace-only
  segments. Recompute what was stored from the old word times.

## 1. What whisper.cpp does with VAD

This reading is from the v1.9.5 source. The 140136e build used for the runs matches it on every result below.

- **The audio is compressed.** `whisper_vad()` (`src/whisper.cpp`) keeps the speech regions Silero finds, padded by
  `vad_speech_pad_ms` (400 ms in sniff_machine's request). It joins them into one compressed audio. After each region
  come 0.1 s of the audio that follows it (`vad_samples_overlap`, server default) and then 0.1 s of zeros.
- **A table maps compressed times back to original times.** The offset is constant within a region. Over the 0.1 s
  of overlap the map is flat. Over the 0.1 s of zeros it is steep: it covers the whole removed pause.
- **Only segment times are mapped.** `whisper_full_get_segment_t0/t1()` pass through that table
  (`map_processed_to_original_time()`). Token times are not mapped: `examples/server/server.cpp` writes `start`,
  `end` and `t_dtw` of each token from `whisper_full_get_token_data()`, on the compressed timeline. v1.9.5 has a
  `whisper_full_get_token_t0()` that maps token times, but the server does not call it, and nothing maps `t_dtw`.
- **With `max_len=1` and `split_on_word`, each segment's start is the map of its first token's time.**
  `whisper_wrap_segment()` starts each one-word segment at that token's time. The exception is the first word of a
  segment that Whisper itself started, which keeps that segment's timestamp. On the test audio below, 48 of 3242
  segment starts were not the map of their first token's time.

## 2. What goes wrong

`whisper_words()` computes `start = t_dtw + (segment.start - token.start)`, which is the offset at the word's token
time. That offset is right when the token time and the DTW time lie in the same speech region. Around a pause they
often do not. On the test audio of section 4, which has a join every 6.4 s, the DTW time comes a median 0.7 s after
the token time, and 1.7 s or more after it for one word in ten. Three things follow.

- **The token time is in the region before the pause and the DTW time in the one after it.** The word takes the
  earlier region's offset and lands in the removed pause, early by up to its length.
- **The token time is inside the 0.2 s join.** The table maps it either to the end of the previous region (the flat
  part) or to anywhere inside the removed pause (the steep part), and the word moves with it.
- **Two regions touch.** This happens when a pause is shorter than twice the padding, or when speech is cut at
  `vad_max_speech_duration_s`. The offset then drops by 0.2 s, and words near the cut are 0.2 s off.

The end, `t_dtw(last token) + (segment.end - token.end)`, has a worse version of the same problem. The segment end
is the map of the next word's token time, or the start plus 0.1 s. Before a removed pause, that is the next region's
offset.

The median check (more than 2 s from the segment times) cannot see any of this, because only a few words per pause
are affected. Comparing the port's output with sniff_machine's output could not see it either, since both use the
same formula.

## 3. Public reproduction

jfk, then 30 s of generated silence, then jfk again:

```
ffmpeg -i jfk.mp3 -ar 16000 -ac 1 -c:a pcm_s16le jfk.wav
ffmpeg -f lavfi -i anullsrc=channel_layout=mono:sample_rate=16000 -t 30 -c:a pcm_s16le gap.wav
ffmpeg -i jfk.wav -i gap.wav -i jfk.wav -filter_complex "[0:a][1:a][2:a]concat=n=3:v=0:a=1" -c:a pcm_s16le jfk_gap_jfk.wav
```

The audio was sent to whisper-server (140136e, large-v3-turbo q8_0, `--dtw large.v3.turbo`, Silero v6.2.0) with
sniff_machine's request parameters and `language=en`. The VAD log puts the second copy's region at 40.94 s. Times
are in seconds; the last column is the same audio sent with `vad=false`, which gives plain DTW times:

| Word | `whisper_words()` now | With the fix | Without VAD |
| --- | --- | --- | --- |
| country. | 10.37–10.61 | 10.37–10.61 | 10.38 |
| And | 12.07–12.17 | 41.50 | 41.50 |
| so, | 12.43–15.56 | 41.86–42.04 | 41.86 |
| my | 15.69–42.51 | 42.18 | 42.20 |
| fellow | 42.54 | 42.54 | 42.54 |

The token times of "And so, my" all fall in the 0.2 s join (11.62 and 11.63 s, compressed). The table maps them to
11.41 s, the end of the first copy, and to 14.36 s, inside the pause. Their DTW times are in the second copy. With
3 s of silence instead of 30 s, the same three words are 2.2 to 2.5 s early.

## 4. The fix

`_vad_offsets()` and `whisper_words()` in `core/src/local_transcribe/transcript.py`; tests in
`core/tests/test_transcript.py`.

- **Every segment with tokens is a point of the map:** (its first token's time, its start). This includes segments
  without DTW times.
- **A DTW time takes the offset of one of the two points around it,** the last point at or before it or the next
  one.
- **Points whose offsets differ have a join between them.** All the DTW times that fall between the two points are
  sorted and placed between them: [left point, DTW times, right point]. The join is put at the widest step of that
  sequence. DTW times before it take the left offset; those after it take the right one. The reason: a join adds
  0.2 s to the 0.4 s of padding VAD keeps on each side of a pause, so it is normally the widest gap between words.
  A DTW time before the first point or after the last one takes that point's offset.
- **The end is the last token's DTW time plus the start's offset.** Looking up the end separately would send a
  trailing comma that DTW places after the pause to the far side of it.
- **Segments whose text is only whitespace are skipped,** as empty ones already were. Otherwise they become
  subtitles with a time and no text. Their tokens still count as points.

**Measured on public test audio.** 48 requests used pieces of jfk (cut between words, at three tempos) joined by
generated silence or faint noise of 0.5 to 30 s: 79 minutes, 734 joins, 3242 words. The truth is whisper.cpp's own
map of each DTW time. It was rebuilt from the server's log lines (`whisper_vad: vad_segment_info: orig_start ...
vad_end`) with v1.9.5's segment-aware token rule, and it agrees with the reproduction's no-VAD times within 20 ms.
Word starts further from it than:

| | 0.1 s | 0.5 s | 2 s | largest |
| --- | --- | --- | --- | --- |
| `whisper_words()` now | 824 | 515 | 316 | 45.6 s |
| last point at or before the DTW time | 235 | 150 | 85 | 45.6 s |
| the fix | 76 | 40 | 26 | 29.8 s |

- **Few words get worse.** 8 words were within 0.1 s before the fix and are more than 0.5 s off after it. The
  reverse holds for 475 words.
- **The rule was settled on 24 of the 48 requests.** On the other 24 it leaves 25 words more than 0.5 s off,
  against 92 for the last-point rule and 321 for `whisper_words()` now.
- Silence and faint noise gave similar results.

**Measured on real speech.** A 12-minute French recording sent through the app's command line (140136e,
large-v3, RADV), with the same truth rebuilt from that request's log: 111 speech regions, 110 joins, 1957 words.

| | 0.1 s | 0.5 s | 2 s | largest |
| --- | --- | --- | --- | --- |
| `whisper_words()` now | 132 | 39 | 11 | 10.6 s |
| last point at or before the DTW time | 41 | 12 | 2 | 2.3 s |
| the fix | 28 | 6 | 0 | 1.7 s |

The old formula's rate here (2.0% of starts over 0.5 s) is close to how often the fix moves stored starts by more
than 0.5 s (1.7%, section 5).

**Limits.**

- **The rule is a heuristic tied to the request's VAD settings** (400 ms padding, 500 ms minimum silence). Re-check
  it if they change.
- **Some errors remain.** Of the 26 words more than 2 s off, read against the server's log:
  - 13 are in a speech region where no word's token time falls, so its offset is nowhere in the result. This
    includes the largest error, 29.8 s.
  - 8 took the offset of a point inside a join, which can be anywhere across the removed pause. This includes the
    second largest, 27.2 s.
  - 3 have a DTW time inside the join itself.
  - 2 are cut at the wrong step.
- **whisper-server's log has the exact map:** the `vad_segment_info` lines of each request give each region's
  original and compressed bounds. A client that keeps the log can map exactly. Stored results without their logs
  cannot.

## 5. Effect on the stored transcriptions

The old `whisper_words()` and the fix were run read-only over the 1087 results listed in the `transcriptions` table
(3,789,906 words). 1081 of them have at least one word whose start or end moved by more than 0.1 s.

| | over 0.1 s | over 0.5 s | over 2 s | over 10 s | largest |
| --- | --- | --- | --- | --- | --- |
| Word starts moved | 213,231 | 65,961 | 21,264 | 1,105 | 153.7 s |
| Word ends moved | 657,500 | 78,588 | 15,536 | 826 | 91.0 s |
| Results with a start moved | 1080 | 1066 | 1030 | 240 | |

- **Ends move more often than starts.** The end formula changes for every word, which gives many small moves.
- **No result is refused by the median check, before or after the fix.** After it, the medians of the 1080 results
  with 50 timed words or more are 0.14 to 0.46 s.
- **Where the rules disagree, the result is uncertain.** The last-point rule and the fix disagree on 98,528, 23,543,
  7,899 and 440 starts (over 0.1, 0.5, 2 and 10 s). The stored results have no truth, so these counts say how much
  changes, not how much is now right.

## 6. What to change in sniff_machine

- **In `whisper_words()`:** replace the offset formula with the lookup of section 4 (`_vad_offsets()` can be copied
  as it is), and give the end the start's offset. A word of one token then ends where it starts, since a DTW time is
  a point; `whisper_result_to_srt()`, which writes each word from its start to its end, would write zero-length
  entries.
- **Skip segments whose `text.strip()` is empty,** not only those whose text is empty. None of the 1087 stored
  results has one.
- **Recompute everything derived from the old word times:** the word times stored in the database, the SRT exports,
  and anything assigned by time, such as the speaker of each word.
- **Keep the median check.** It refuses the same simulated changes of whisper.cpp's mapping as before. The numbers
  in its comment become 0.14 to 0.46 s, on the 1080 transcriptions with 50 timed words or more.
- **If the transcription client can keep whisper-server's log,** mapping through the `vad_segment_info` lines is
  exact and better than any rule.
