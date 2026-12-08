# Milestone 0: timed runs

`m0_measure.sh 1`, `2` and `3` run every timed measurement of Milestone 0, one at a time, except one probe run by hand
(see 3):

1. whisper-server on the 12-minute sample: HIP (ROCm image), RADV and AMD's driver on the dGPU with the three models,
   and the default environment once (expected to crash, see `../2026-12-08_m0_whisper/README.md`); NeMo's two presets
   on the 20 tuning recordings and the choice between them; then every diarization engine on the five shortest test
   recordings, to get idle speeds and catch runner problems before the long runs.
2. The diarization engines on the 30 test recordings (the long one last, per engine), NeMo on the iGPU on five
   recordings, whisper on the iGPU and on the CPU, and NeMo on the CPU for the long recording.
3. Added after the results, on tuning recordings only: speakrs at its default threading, with `MATMUL_NUM_THREADS`
   (one of the two thread settings its binary names; the other, `SPEAKRS_AHC_THREADS`, was tried once by hand on
   T08) at 8 and 16, and once beside a Whisper engine working on the GPU.

`m0_tables.py` then builds every table from the raw outputs (`<work>/m0_logs/tables.md`, private): whisper, the
diarization scores per engine and on common recordings, NeMo per device on the same recordings, where the frames are
lost, the engines compared with each other, and two listening lists with time ranges.

Each run waits until the CPU is under 10% busy over 3 s and the dGPU under 20% busy (the load average is not used:
on this machine it sits near 1.7 because of idle kernel workers). Every start and end goes to one timeline, with
CPU, GPU, VRAM and load at the start, so overlaps can be ruled out afterwards. Finished runs are skipped, so any
phase can be started again. The script holds a sleep inhibitor lock while it runs
(`systemd-inhibit --what=sleep:idle`).

Outputs, under the work folder of `local/config.json`: `m0_logs/` (timeline, one log per engine or configuration,
the score tables, the NeMo preset choice), `whisper/<configuration>/`, `runs/<engine>/<key>.json` and
`scores/<engine>.json`.
