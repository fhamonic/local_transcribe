# pyannote against NeMo on the channel's recordings: what listening showed, for sniff_machine

2026-12-08. For whoever maintains sniff_machine's diarization and speaker naming (a person, or an agent working in
that repository). Recordings are named by their keys in `local/m0_sets.json` of this project, which maps each key to
its content id and diarization id; people are speaker ids of sniff_machine's `speakers` table. Person 1 is the
channel's main voice. Nothing here names a person.

## Summary

- **pyannote splits the main speaker.** In 9 of 16 recordings where pyannote and NeMo disagreed on the number of
  speakers, the owner heard that pyannote's extra labels were the main speaker (person 1); in 5 of them every label
  was. NeMo did not split them. Over the 20 recordings now annotated, pyannote's labels give the right number of
  people in 6, NeMo's in 15.
- **pyannote also gives person 1's speech to guests, inside the guests' turns.** In all 14 stretches checked by ear
  where NeMo said person 1 and pyannote said a guest, it was person 1. pyannote was right in none of them. These
  errors sit below the level of a label, so naming labels cannot fix them, and the transcript gives person 1's words
  to the guest.
- **Overlap is where most of it starts.** In 5 of the 14 stretches person 1 talks over a guest: NeMo marked both
  voices, pyannote's exclusive output (which sniff_machine attaches words to) kept only the guest. In 6 of the 14,
  pyannote's own overlapping output did mark person 1, and its exclusive output dropped it.
- **What to change in sniff_machine** (section 4): check turns inside guest labels against the registered voices; use
  pyannote's overlapping output or a second diarizer to flag disputed regions; let several labels map to one person;
  and stop using pyannote's labels as the truth when evaluating naming.

## 1. What was compared

- 30 test recordings of the stored set (R01 to R30, 1067 minutes, 1 to 6 speakers), and 20 more for tuning.
- pyannote: the stored community-1 results (`exclusive_diarization` for the words, `diarization` for overlap).
- NeMo: NeMo-Speech.cpp 0.3.1 with Nemotron 3 Diarization (q8_0, offline preset), on Vulkan.
- speakrs, a Rust port of community-1, was measured too. It reproduces pyannote's labels, and gave the guest's label
  in all 14 stretches below.
- Truth, in two steps of listening by the owner:
  1. the minority labels of the 16 recordings where the speaker counts disagreed, annotated per label in the
     database (`speaker_labels`, source `human`); 20 test recordings are now annotated;
  2. 14 stretches of 1 to 3 s where NeMo's label for person 1 and pyannote's label for a guest disagreed, picked by
     length among NeMo's "person 1" words that the annotated pyannote labels give to someone else.

The full measurements, and the tools that produced them, are in PLAN.md section 3.6 and in this folder
(`score.py`, `persons_eval.py`; the listening lists are private, under `local/work/m0_logs/`).

## 2. Findings

### 2.1 The main speaker split into several labels

| Recordings | What the extra pyannote labels were |
| --- | --- |
| R06, R07, R09, R10, R12 | every label is person 1 (2 or 3 labels each) |
| R18 | two of three minority labels are person 1; one is a guest (under 2% of the speech) |
| R25, R28 | one minority label each is person 1; the others are guests |
| R26 | two minority labels are person 1 (one under 2% of the speech); the other four are guests |
| R08 | the minority label is a real guest (pyannote right) |

Scored against people (labels of one person merged) on the 20 annotated recordings, pyannote's labels split one
person 15 times, NeMo's once. Splits do little harm once a voice is registered: every part of person 1 that a split
produced still matched person 1's voice (WeSpeaker ResNet34-LM vectors, cosine 0.6 or more). They do make the speaker
count wrong, and each extra label must be named.

### 2.2 Person 1's speech inside guests' turns

The 14 stretches, all person 1 by ear:

| Recording | Time | pyannote gives it to | What the owner heard | NeMo |
| --- | --- | --- | --- | --- |
| R23 | 14:08 | speaker 19 | person 1, a clip mislabelled among that guest's clips | person 1 |
| R23 | 15:52, 22:01, 23:59, 28:18 | speaker 2 | person 1, a few seconds inside a longer turn of the guest | person 1 (with a short overlap at 15:52, 23:59 and 28:18) |
| R24 | 28:15 | speaker 13 | person 1 talking over the guest | both voices |
| R24 | 33:06 | speaker 13 | person 1 with a deeper voice than usual | person 1 |
| R08 | 11:57 | speaker 10 | person 1 far from the microphone | person 1 |
| R28 | 12:46 | speaker 11 | person 1 | person 1 |
| R28 | 13:23, 15:22 | speaker 11 | person 1 talking over the guest | both voices |
| R13 | 03:01 | speaker 20 | person 1 with a higher voice than usual | person 1 |
| R13 | 05:34, 08:20 | speaker 20 | person 1 talking over the guest | both voices |

Four kinds of error, from most to least frequent here:

1. **Overlap** (5): person 1 talks over a guest. pyannote's exclusive output keeps one speaker per instant and kept
   the guest. Its overlapping output marked person 1 for 42–56% of the stretch in 3 of these 5 (R24 28:15, R28 15:22,
   R13 08:20) and not at all in 2.
2. **Short replies inside a long turn** (4, all R23): a few seconds of person 1 inside a longer turn of the guest (16
   and 22 s where the owner gave the length). pyannote's overlapping output does not mark person 1 there either.
3. **Unusual voice** (3): deeper or higher than usual, or far from the microphone.
4. **Plain mislabel** (2).

The times are those of the stretches checked, rounded to the second; each is 1 to 3 s long.

How much of this there is: over the annotated recordings, NeMo gives person 1 466 words that the annotated pyannote
labels give to someone else. A check of the audio with WeSpeaker vectors, calibrated where every engine and the truth
agree (1 false flag in 338 person-1 pieces of 1 to 3 s, 0 in 285 other-person pieces, with a 0.1 margin), found:

- 219 of those words in pieces of 1 s or more that sound like person 1;
- 49 that sound like the other person;
- 198 in pieces under 1 s, which it could not judge.

On the 8 stretches of 2 s or more, the check had said person 1 for 7; the eighth (R24 28:15) is the overlap where
both voices speak. The listening found person 1 in all of them, and in the 6 shorter ones.

### 2.3 Where NeMo is weaker

- **Speech boundaries.** NeMo marks 10.6% more speech than pyannote (median over the 30 recordings) and agrees with it
  on 83% of frames, and on 94.8% of the frames where both hear speech. Who is right at those edges (silence, music,
  laughter) was not listened to.
- **Small labels.** For 5 people holding 2% or more of the speech, NeMo puts under half of their words in a label of
  their own (R08 speaker 10, and unknown speakers of R20, R25 and R30 with 2 to 12 words each). For the R08 guest,
  part of what the truth calls the guest is person 1 (the 11:57 stretch).
- **The other direction was not listened to.** No stretch was checked where NeMo gives a guest's speech to person 1
  and the voice check agrees with pyannote (the 49 words above), nor the 73 words where pyannote (and speakrs) give a
  guest's speech to person 1 and the voice check says otherwise. NeMo's precision on guests is therefore not
  established.
- At most 8 speakers per recording; no speaker vectors (they are computed from its turns, which works as well as
  from pyannote's: cosine 0.966 to 0.998 with pyannote's stored vectors for the same speaker).

### 2.4 Cost

| | pyannote community-1 | NeMo Nemotron 3 (offline preset) |
| --- | --- | --- |
| Speed, this machine | 19× real time on the GPU (ROCm), 2.1× on CPU (one 12-minute sample) | 502× on the GPU (Vulkan), 42× on CPU (30 recordings) |
| GPU memory | PyTorch and its ROCm runtime | about 0.13 GB, whatever the length |
| RAM | | grows with the length: 0.9 GiB for 46 minutes, 7.8 GiB for 7 hours |

## 3. What this means for evaluating sniff_machine

- **pyannote's labels are not a truth for naming.** Any score of naming computed against pyannote's turns, even with a
  person per label, charges the right answer wherever pyannote put person 1 inside a guest's turn, and hides the
  errors pyannote makes there. In this study that reversed the ranking of two engines until the disputed stretches
  were heard.
- **Annotating per label is not enough** for the four errors above; they need turn-level checks, or listening to the
  places where two diarizers disagree.

## 4. Changes to consider in sniff_machine

In order of expected value for the effort:

1. **Re-check turns inside guest labels against the registered voices.** For each exclusive turn of 1 s or more in a
   label named as someone else (or unnamed), compare its embedding with the registered voices; when it is closer to
   another registered voice by a margin (0.1 worked here with WeSpeaker vectors on 1 to 3 s pieces), reassign the
   turn or flag it. This covers short replies inside long turns, unusual voices and plain mislabels: 9 of the 14
   stretches. sniff_machine already stores an ECAPA embedding per turn; the same check with those is untested (17 of
   18 whole pyannote turns agreed with the WeSpeaker verdict in a quick comparison).
2. **Use the overlapping output for words in overlapped speech.** Where pyannote's overlapping `diarization` has a
   registered voice active beside the label the exclusive output kept, do not silently give the word to the kept
   label: flag it, or attach it to both speakers. This catches the overlap cases where pyannote saw person 1 (3 of
   the 5 here).
3. **A second diarizer as a flag.** NeMo runs at 500× real time on the GPU in 0.13 GB. Regions of 1 s or more where
   NeMo and pyannote disagree concentrated pyannote's turn-level errors here; send them to check 1, or to review.
4. **Several labels, one person.** Let the automatic labelling give the same speaker to several labels of one
   diarization when each matches that voice; sniff_machine's `speaker_labels` table already allows it. This removes
   the split speakers from what the user sees.
5. **Evaluate against listened annotations.** Score changes to the pipeline with turn-level truth on a few
   recordings (the 14 stretches above are a start), not against pyannote's own labels. `persons_eval.py` in this
   folder scores any diarization against people from `speaker_labels`.

## 5. Limits

- One channel, one main voice, French. The 14 stretches were chosen where the two engines disagreed and NeMo said
  person 1, so they measure pyannote's errors in that direction, not either engine's error rate overall.
- Overlap counts as "person 1" here when person 1 talks over a guest; both are speaking.
- The voice check and the naming use the same embedding network as pyannote's and speakrs's clustering.
- The word counts use the word times stored in sniff_machine, and `whisper_words()` places about 2% of words more
  than 0.5 s off, mostly the first words after a pause ([NOTE_vad_word_times.md](../2026-12-08_m0_whisper/NOTE_vad_word_times.md)).
  Those words were scored at the wrong instant. The listening is not affected.
- The listening times are rounded to the second; the private list (`local/work/m0_logs/listening_merges.md`) has the
  exact ranges.
