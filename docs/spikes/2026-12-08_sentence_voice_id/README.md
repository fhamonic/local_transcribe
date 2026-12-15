# Speakers from sentence embeddings, without diarization (2026-12-08)

The commands behind section 3.4 of [PLAN.md](../../../PLAN.md). Everything reads the sniff_machine database read-only and prints speaker ids and recording keys (R01.. of `local/m0_sets.json`), never names or content ids. `common.py` reads the machine paths from `local/config.json` (ignored). The cache folder holds voice embeddings, one file per recording key: keep it outside the repository.

```bash
# No GPU, database only
python3 db_stats.py      # sentence lengths and mixed sentences on all 417 diarized transcripts
python3 turn_proxy.py    # stored per-turn ECAPA embeddings against the registered voices, by turn length

# The proposal end to end, on the recordings where a person named speakers (R02, R11, R20, R22, R23)
docker run -d --name probe_wtpsplit --device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=0 \
    -e HF_HUB_OFFLINE=1 -p 127.0.0.1:8077:3000 amd_wtpsplit:latest
docker run -d --name probe_speechbrain --device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=0 \
    -p 127.0.0.1:8076:3000 amd_speechbrain:latest
python3 sentence_e2e.py compute "$CACHE"   # SaT sentences without diarization, one ECAPA embedding each
python3 sentence_e2e.py report "$CACHE"    # per sentence: correct / unknown / wrong name, false accepts, clustering
python3 followup.py "$CACHE"               # per sentence, per group and per pyannote label, references from other videos
python3 low_scores.py "$CACHE" R20 SPEAKER_00 1   # the sentences of a label that score low against its speaker, and how much speech they hold
python3 frame_agreement.py "$CACHE"        # the grouping against pyannote, per word and per 10 ms frame
python3 sentence_e2e.py compute "$TRIM" trim   # variant in a second cache: pauses over 1 s between words left out of the audio
python3 followup.py "$TRIM"; python3 frame_agreement.py "$TRIM"
docker rm -f probe_wtpsplit probe_speechbrain

# Cost on CPU only ($P holds test.wav and input.json: {"text": ..., "segments": [[start, end], ...]})
docker run --rm --network none --entrypoint python3 -v "$P:/data:ro" -v "$PWD/ecapa_cpu_probe.py:/probe.py:ro" \
    amd_speechbrain:latest /probe.py /data/input.json /data/test.wav
docker run --rm --network none -e HF_HUB_OFFLINE=1 --entrypoint python3 -v "$P:/data:ro" \
    -v "$PWD/sat_cpu_probe.py:/probe.py:ro" amd_wtpsplit:latest /probe.py /data/input.json
```

Notes:

- Without `-e HF_HUB_OFFLINE=1` the `amd_wtpsplit` container sat at 0% CPU for four minutes and never answered `/health` here. With it, it was ready in seconds. The image does not set the variable itself.
- A sentence's audio runs from its first word to the next sentence's first word, at most 1.5 s after the start of its own last word (word end times are unreliable).
- Truth for a sentence is the pyannote label most of its words fall in. A sentence is "mixed" when 20% or more of its words fall in other labels.
- Names are read from the database at report time. On 2026-12-08 four labels were checked by listening and corrected there: in R11 the label first named as speaker 1 is a synthesized voice (now speaker 8) and the other main label is speaker 1; the main label of R20 and one label of R23 are speaker 1 too. The figures in PLAN.md are from the run after that correction: 92 / 86 / 73% recognised per sentence over four recordings (R02 alone: 93 / 85 / 69%, as before).
- R20 has background music and clips of other voices under its main label (reported after listening). `low_scores.py` shows its low-scoring sentences hold few words and little speech. The `trim` variant merges most of them into the main group there, and blurs the two speakers of R23.
- The per-frame score of `frame_agreement.py` is low (47 to 80%) because a sentence span includes the pauses inside it. The per-word score (86 to 99%) is the one a transcript shows.
