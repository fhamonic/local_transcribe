# Milestone 0: diarization bake-off

Three candidates that need no PyTorch are compared on the same recordings, against the stored pyannote community-1
diarizations of the owner's data:

| name | what runs | device |
| --- | --- | --- |
| A, `speakrs_cpu` | speakrs 0.8.1 (pyannote segmentation 3.0 + WeSpeaker ResNet34 + PLDA/VBx, in Rust) | CPU (its GPU modes are CUDA only) |
| B, `nemo_*` | NeMo-Speech.cpp 0.3.1, Nemotron-3-Diarization q8_0 (at most 8 speakers) | Vulkan, or CPU |
| D, `route_d_cpu` | sentences from the transcript (SaT ONNX), Silero VAD, one WeSpeaker ResNet34-LM ONNX embedding per piece of about 6 s, average-linkage grouping | CPU |

Recordings: 30 test recordings (R01 to R30, 1067 minutes, 1 to 6 speakers, one of them several hours long) and 20
tuning recordings (T01 to T20). Both lists are drawn deterministically by `select_sets.py` and kept outside the
repository (`local/m0_sets.json`), with the audio and the reference.

## Rules fixed before the test-set runs (2026-12-08)

These were written down after the builds and the tuning, and before any engine ran on more than the shortest test
recording.

1. **The test set is used once.** Every choice is made on the tuning recordings. D is frozen as tuned (split 6 s, VAD
   threshold 0.5, minimum speech 0.5 s, core pieces 3 s, threshold 0.55, reassignment on, no minimum group size).
   NeMo's preset (`v3-streaming`, the default, or `v3-offline`) is chosen on T01 to T20 under Vulkan, with D's
   objective: median words + median other-speaker words; ties go to the speaker count, then to the default. Only the
   chosen preset runs on the test set.
2. **D and the frames criterion.** D's turns cover the speech inside sentences only. Even with perfect grouping it
   reaches 89.6% median frames on the tuning set, so it cannot meet the 90% frames criterion by construction. It is
   reported as failing that criterion as written, and judged on words and on other speakers' words.
3. **Failures.** `score.py` is not changed. Medians are compared on the recordings that every engine completed,
   computed from the per-recording score files; each engine's own medians are given beside them. A failed recording
   counts as a miss in the speaker-count criterion (8 in 10, so 24 of 30).
4. **Speed.** The long recording holds a large share of the test minutes. Speed is reported as the per-recording median of
   times real time, and overall with and without that recording.
5. **Timing conditions.** One timed run at a time, started only when the 1-minute load average is under about 1, with
   the start and end of every run in one log. The audio is read into memory before each timer starts.
6. **The reference is not neutral.** It is pyannote's output. speakrs runs pyannote's own segmentation and embedding
   models, and D uses the same embedding network, while NeMo shares neither. Agreement with the reference therefore
   favours A and D. The scores rank the engines; listening to each engine's worst recordings is what decides.

Whisper (in `../2026-12-08_m0_whisper`): the headline is the second request; the first is reported as the first
request of a session, because the state of the driver's shader cache is not controlled.

## Added after the runs (2026-12-08, 11:30)

The rules above are left as they were written at 04:33, except that the long recording's exact length was later
replaced by a vaguer phrase, since it could identify the recording. An audit of the runs found where practice and
history differ from them:

- **Rule 5 was applied differently.** The 1-minute load average on this machine sits near 1.7 when idle, because of
  kernel workers waiting in D state that use no CPU, so a gate on it would never open. The driver
  (`../2026-12-08_m0_measure/m0_measure.sh`) gated instead on CPU use under 10% over 3 s and the dGPU under 20% busy.
  Every one of the 186 runs of phases 1 and 2, and of the 10 speakrs runs on tuning recordings after them, passed on
  the first sample (CPU 5% or less, GPU 14% or less). The load average at the
  starts was often higher (median 3.1, up to 13.8): it is mostly the decaying tail of the previous run, 5 s earlier.
  System jobs ran during a few long runs (an apt upgrade for about a minute, a locate index update, firmware checks);
  speakrs's time per minute of audio stays within 3.4% of its median across the 30 recordings, and NeMo on the CPU
  within 1%.
- **R06 was not untouched.** While the engines and runners were being built (03:23 to 04:33), they ran on R06 for
  smoke tests, including NeMo's streaming preset that was later not chosen, and the scores of those runs were read.
  Their outputs were deleted; every R output scored here was written during the timed runs.
- **The "others" score was added after looking at the test set.** It came from a check of score.py on R01 to R30: a
  fake engine that gives every frame to one speaker reaches a median of 83.6% on frames and 90.1% on words. That run
  used the reference only, no engine output.
- **D was designed on five test recordings.** The sentence route was explored before Milestone 0 on R02, R11, R20,
  R22 and R23, the recordings where a person had named speakers (PLAN.md section 3.4). Its scores there are not blind.
- **Unequal tuning.** D was tuned over 32 configurations on T01 to T20. B ran at its defaults apart from the choice
  between its two presets, and A ran at its defaults.
- **D reads the transcript.** Its time excludes transcription, while A and B start from the audio alone. It cuts at
  the transcript's word starts, which is what the words score uses, so the words score favours D over its frames
  score.
- **Threads.** Each CPU engine ran with its own default threading: speakrs about 4.6 cores busy (8 threads), NeMo on
  the CPU about 3.9, D more (ONNX Runtime's default; not recorded, but the load after its runs suggests most of the
  16 threads). speakrs's two thread settings, `MATMUL_NUM_THREADS` (8, 16) and `SPEAKRS_AHC_THREADS` (16), were
  tried afterwards on tuning recordings: neither sped it up (`SPEAKRS_AHC_THREADS` at 16 ran 4% slower, once) nor
  changed its labels.

## Files

- `m0common.py`: configuration, the read-only database, the two recording lists
- `select_sets.py`: draws the two lists
- `score.py`: scores runs against the reference; the rules are in its header
- `run_common.py`, `run_speakrs.py`, `run_nemo.py`: run A and B under `/usr/bin/time`, with a memory guard
- `route_d.py`, `run_route_d.py`, `tune_route_d.py`, `route_d_check.py`: candidate D, its tuning and its checks
- `voices_compare.py`: compares the voice vectors of pyannote and of the older ECAPA path
- `vectors_on_turns.py`: voice vectors computed with the WeSpeaker ONNX model on an engine's turns, against
  pyannote's stored vectors (tuning recordings)
- `pick_nemo_preset.py`: applies rule 1 to NeMo's two presets
- `persons_eval.py`: after the owner's listening, the engines scored against people (labels of one person merged),
  then on naming a registered voice: the main person, and guests registered from a recording's first half. Its truth
  is pyannote's turns with a person per label, which favours speakrs (PLAN.md section 3.6)

Results: PLAN.md section 3.6; tables built by `../2026-12-08_m0_measure/m0_tables.py`.
