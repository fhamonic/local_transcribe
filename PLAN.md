# Plan: local transcription, speakers, chapters and cuts for non-experts

Status: decisions taken on 2026-12-08 (section 10); Milestone 0 measured on Linux, and by hand on Windows + AMD (section 3.6), with NVIDIA and English still open. The command-line core of M1 runs on both systems (section 9). Section 3 separates what was measured on this machine from what was only read in documentation.

## 1. Summary

- **Ship no Docker and no user-installed Python.** The sniff_machine containers cannot be the product: each image is 25 GB and is built on the user's machine, the Whisper one is compiled for one GPU family, the pyannote one needs a Hugging Face token to build, and all reach the GPU through `/dev/kfd`, which does not exist on Windows.
- **NVIDIA duplicates of the containers would work on Linux, and do not solve the problem.** Section 4.1 has the detail: they still need Docker, and on Windows only NVIDIA cards get through, so Windows + AMD stays closed.
- **Reuse the contracts and the logic, not the containers.** Each model stays behind the HTTP interface sniff_machine already uses (`/inference`, `/diarize`), through an adapter where the engine is a command line; `/embed` is dropped (section 5.2). The app starts each engine as a local child process instead of a container. The clients, the word-time mapping, the turn and voice logic and the LLM client carry over.
- **One GPU backend for all four cells: Vulkan.** A portable whisper.cpp build with Vulkan ran the exact sniff_machine request on this machine's RX 7900 GRE, with its own drivers, at 8.0–8.6× real time with large-v3 and 25–27× with large-v3-turbo (HIP: 13.5× and 39×), with DTW word times on every word (section 3.6). It needs the app to choose the GPU driver and device: with nothing set, AMD's Linux driver crashes it. On Windows the same card ran at 10.0 to 10.5× with large-v3 under AMD's driver as it is. One binary per OS should then cover AMD, NVIDIA and Intel; Intel GPUs and the NVIDIA cells are not tested yet.
- **Diarization: NeMo's Nemotron, decided by listening (decision 6).** pyannote community-1 through PyTorch is the quality reference but costs 1.6–3 GB of runtime per GPU vendor and on Windows+AMD only supports RX 7000/9000. On CPU it runs at 2.1× real time here. Of the PyTorch-free candidates measured on 30 stored recordings (section 3.6), speakrs (pyannote's pipeline ported to Rust) stays closest to pyannote but runs at 4.9× real time on CPU; NeMo's Nemotron runs at 500× on the GPU and 42× on CPU. Listening showed that pyannote and speakrs split the main speaker in 9 of 16 recordings where NeMo did not, which naming a registered voice undoes. The scores against pyannote also suggested that NeMo puts guests' speech under the main speaker; in all 14 such stretches checked by ear the main speaker was speaking, and in the 9 without overlap pyannote was wrong. The other direction, heard at the start of M2, found the words NeMo gives to the wrong person there only in overlapped speech, and pyannote also giving guests' speech to the main speaker (section 3.6). So NeMo is the default (decision 6, section 10) and speakrs an option. The route without a diarization model (one voice embedding per sentence) scored lowest on other speakers' speech and on the speaker count, and is not kept (section 5.3).
- **Chapters and cuts are the product.** No existing free app found does them (section 3.3). The LLM never writes a timestamp: it picks numbered paragraphs, and code maps them to word times.
- **Shape:** a desktop app (Tauri shell, web UI), a Python core without PyTorch that orchestrates, and engines as sidecar processes, one GPU engine at a time (an engine on the CPU can run beside it). Small installer, models downloaded on first run according to the detected GPU.

## 2. Requirements and the constraint that decides

| Requirement | Consequence |
|---|---|
| Non-experts (youtubers) | One installer. No terminal, no account, no token. Clear progress and errors. |
| Linux and Windows, AMD or NVIDIA | Four cells. The tightest is **Windows + AMD GPU + nothing to install**: every runtime is chosen for that cell first. |
| Timecoded transcript, who speaks, named voices | Word-level times, diarization, a voice library that recognises a named speaker in later videos. |
| Chapters and proposed cuts | A local LLM step, deterministic detectors, a review UI, exports to YouTube and to video editors. |
| Local | Audio, transcripts and voiceprints stay on the machine. A remote LLM is opt-in. |

"Voice identification" (decision 7, section 10): the YouTuber registers their own voice, and the voices of other YouTubers who appear in the video, as references; the app then produces a transcript in which each speaker is named after the registered voice it matches, and everyone else stays an unnamed speaker ("Speaker A, B"). Naming a speaker in one video can also register that voice for the next ones, as `speakers/identify_speakers.py` does in sniff_machine.

Languages: French and English (section 10). The pipeline assumes neither, so other languages can be opened later at the cost listed there.

## 3. Evidence

### 3.1 Measured on this machine (2026-12-08)

Machine: Ryzen 7 7800X3D, Radeon RX 7900 GRE 16 GB, Ubuntu 22.04, kernel 6.8. Sample: the 12-minute sample, 736 s, French, 4 speakers (kept outside the repository). Scripts: [spikes/2026-12-08_backend_probe/](spikes/2026-12-08_backend_probe/).

| What | Result |
|---|---|
| Whisper large-v3, existing `amd_whisper` image (HIP/ROCm) | 54.5 s and 54.3 s: **13.5× real time** |
| Same whisper.cpp pin (v1.9.5 + a46fadb), built with `-DGGML_VULKAN=ON`, same server flags, same request | 79.9 s and 78.8 s: **9.3× real time** (1.46× slower than HIP). This ran in a container with Mesa 25.2.8 and a build tuned to this CPU; the portable build on the host's own drivers runs at 8.0–8.6× (section 3.6). |
| GPU memory, Whisper large-v3 | about 4.3–4.8 GB with HIP, 3.9–4.5 GB with Vulkan (card usage minus the 1.2 GB the desktop holds). Remeasured in section 3.6 against the reading taken before the server started: 5.0 GiB at peak with HIP, 4.6–4.7 GiB with the portable Vulkan build. |
| DTW word times with Vulkan | all 1944 words have one. Against HIP, 92.4% of matched words start within 100 ms (median difference 0). |
| Text, HIP against Vulkan | 9.3% of words differ after normalisation, mostly spellings of one person's name (remeasured in section 3.6 with the portable build: 6.5–9.1%). For scale: the result stored in October differs from today's HIP run by 13.0% (cause not investigated: an older image or other parameters). |
| Run-to-run, same backend | identical words and times (only `no_speech_prob` of 3 segments differs) |
| Vulkan `whisper-server` binary | 39 MB. Needs `libvulkan.so.1`, `libgomp`, `libstdc++`. Ran with Mesa RADV 25.2.8. |
| pyannote community-1 on the GPU (ROCm) | 38.3 s: **19.2× real time**. One cold run: its segmentation stage took 21 s against 10 s on CPU, so a warm server is faster. |
| pyannote community-1 on **CPU only** (16 threads) | 355 s: **2.1× real time**. 97% of it is the speaker-embedding stage. |
| CPU against GPU diarization | 4 speakers both; same speaker on 98.66% of speech time. GPU today equals the stored October result. |
| pyannote offline | both runs used `--network none`: no token and no network at run time |
| pyannote's own speaker vectors | one 256-dim vector for each of the 4 speakers. CPU and GPU vectors have cosine 1.000; different speakers at most 0.30. |
| Size of the current images | `docker images`: 25.2 to 26.8 GB each (three share the 25.3 GB `rocm/pytorch` base) |
| Evaluation data already on disk | 417 diarizations in the database (418 result files), each with wav and transcript and pyannote's speaker vectors: 159 hours from 2 channels, from under a minute to several hours long; 397 transcribed videos whose yt-dlp info has 3 or more chapters; 8 named speakers (one is a synthesized voice); 14 labels decided by a person, 12 with a name and 2 marked as nobody known. All 1087 transcriptions are French, run with the language forced to French: nothing in English. |

Two limits of the Vulkan run. It used the container's Mesa 25.2.8, not the host's 23.2.1: a shipped binary uses whatever driver the user has. And the probe build used `-march=native` (whisper.cpp's default) on Ubuntu 24.04: a shipped binary must be built with `-DGGML_NATIVE=OFF` against an older glibc. Milestone 0 did both (section 3.6; requirements in [spikes/2026-12-08_m0_whisper/README.md](spikes/2026-12-08_m0_whisper/README.md)): the portable build (20 files, 68 MB) runs on the host's Mesa 23.2.1, and needs glibc 2.34 or newer, `libgomp` and a GCC 12 C++ runtime (`GLIBCXX_3.4.30`); section 7 says which of these the app ships.

### 3.2 Reported by documentation and research (not run here)

| Topic | Finding | Source |
|---|---|---|
| Docker on Windows with AMD | AMD: "WSL2, where /dev/kfd doesn't exist". Docker Desktop's GPU page covers NVIDIA only. | ROCm 10.2.0 release notes; Docker GPU docs |
| PyTorch on Windows + AMD | Supported for RX 7000/9000 and recent Ryzen iGPUs only, on Windows 11 25H2 with Adrenalin 26.11.2. No RX 6000. Wheels from AMD's index, 1.6–1.7 GB per GPU family. | ROCm compatibility matrix |
| PyTorch + CUDA | 2.1 GB wheel on Windows, about 3.0 GB on Linux | download.pytorch.org |
| ONNX Runtime | DirectML is legacy (last package March 2026). The ROCm provider was removed. The WebGPU provider is the only one covering all four cells, and is beta. | onnxruntime releases, Microsoft docs |
| whisper.cpp binaries | Upstream publishes **no Vulkan binary** for any OS. Vulkan is tested upstream only on Linux+NVIDIA and macOS. Untriaged crash reports exist for AMD on Windows. | whisper.cpp releases, issues #3806, #3723 |
| whisper.cpp word times | With VAD, `verbose_json` gives token times on the VAD-compressed timeline (issue #4046, fix not merged). `whisper_words()` in sniff_machine corrects this, but wrongly after a removed pause (section 9, M1 status). `--dtw` is silently dropped unless `--no-flash-attn` is given. | whisper.cpp issues #4046, #3662 |
| pyannote community-1 licence | CC-BY-4.0, gated only to collect an email. The licence text allows redistribution with attribution. No statement from pyannote about mirrors of community-1 specifically. | Hugging Face model card, CC BY 4.0 text |
| pyannote telemetry | On by default; off with `PYANNOTE_METRICS_ENABLED=0` (already set in the sniff_machine image) | pyannote-audio source |
| pyannote on CPU elsewhere | 28.5 min per hour of audio on 16 cores; a 3–4× CPU speed-up is an open pull request | memozero.io benchmark; pyannote-audio PR #2048 |
| Diarization without PyTorch | **speakrs** (Rust, Apache-2.0): the community-1 pipeline with PLDA and VBx, CPU and CUDA, returns speaker vectors through its Rust library only (not its command line: sections 3.5 and 3.6), self-reported error rate equal to pyannote for its CUDA and CoreML modes. **Nemotron 3 Diarization** (NVIDIA, open licence, ungated, up to 8 speakers) runs in NeMo-Speech.cpp, which has Vulkan builds; it returns no speaker vectors. sherpa-onnx has no VBx clustering. | project READMEs |
| Speaker vectors | Published error rates on VoxCeleb1-O: WeSpeaker ResNet34 (inside community-1) 0.80%, SpeechBrain ECAPA 0.90%. Different protocols. | WeSpeaker and SpeechBrain READMEs |
| llama.cpp | Publishes Vulkan binaries for Windows and Ubuntu. `llama-server` is OpenAI-compatible with JSON-schema output. Prompt processing is slower on Vulkan than CUDA. | llama.cpp releases and docs |
| Local LLMs for 8–16 GB | Qwen3.5-4B (2.7 GB), Qwen3.5-9B (5.7 GB), Gemma 4 12B (7.0 GB): Apache-2.0, 131k–262k context | Hugging Face |
| YouTube chapters | First timestamp `00:00`, at least three, ascending, each at least 10 s | YouTube Help 9884579 |
| Editor formats | FCP7 XML covers Premiere and Resolve. FCPXML covers Final Cut and Resolve. OTIO covers Kdenlive, Resolve and recent Premiere. CapCut imports nothing. Every format assumes a constant frame rate. | auto-editor source, vendor docs |
| Windows signing | Azure Artifact Signing is closed to individuals outside the US and Canada. SignPath Foundation signs open-source projects for free. Unsigned engine binaries get quarantined by antivirus (reported by Vibe, Subtitle Edit, noScribe). | Microsoft docs, signpath.org |

### 3.3 Prior art

Transcription apps:

| App | Stack | GPU on Windows + AMD | Diarization | Chapters or cuts |
|---|---|---|---|---|
| Vibe (MIT) | Tauri 2, Rust sidecar on ggml, Vulkan; HTTP API and CLI | yes | Nemotron 3 | no (LLM summaries only) |
| Subtitle Edit | .NET; downloads external engines on first use | yes | via an external engine | no |
| Buzz | PyQt, PyInstaller, 2.7 GB | transcription only | PyTorch | no |
| noScribe, aTrain | Python + PyTorch, about 3 GB | no (NVIDIA only) | pyannote | no |

Vibe proves the pattern this plan uses: small signed installer, engines as sidecars over localhost HTTP, models downloaded in the app with checksums. Its diarization model returns no speaker vectors, so recognising a named voice across videos is presumably absent (inferred, not read in its documentation).

Cut and chapter tools:

| Tool | What it does | Local | Price |
|---|---|---|---|
| auto-editor (Unlicense) | Cuts silence from the audio level. Exports to Premiere, Resolve, Final Cut, Kdenlive, Shotcut. Command line. | yes | free |
| autocut (Apache-2.0) | Cut a video by editing its transcript. Command line. | yes | free |
| LosslessCut | Manual cutting without re-encoding. Imports segment lists and YouTube chapters. | yes | free |
| Recut | Flags fillers and retakes, XML export | yes | $149 |
| Gling, AutoCut plugin, TimeBolt, Descript | Bad takes, silences, fillers, chapters, exports to the editors | mostly cloud | subscription |

So the pieces exist separately: free transcription apps with no chapters or cuts, free cutters with no transcript intelligence, and paid tools that set what youtubers expect (bad takes, fillers, silences, chapters, export to their editor). No free local tool found combines them, and none names recurring speakers.

### 3.4 Measured: speakers from sentence embeddings, without diarization (2026-12-08)

The idea: cut the transcript into sentences with wtpsplit, compute one ECAPA embedding per sentence, compare it with one reference vector per registered voice, and give the sentence that name above a threshold, "unknown" below. Scripts and commands: [spikes/2026-12-08_sentence_voice_id/](spikes/2026-12-08_sentence_voice_id/). Truth is the pyannote label most of a sentence's words fall in, with the name a person gave that label, so these numbers measure agreement with the current route, not accuracy.

Recordings are named by their key in the Milestone 0 test set (R02, R11, R20, R22, R23). Four labels were checked by listening on 2026-12-08 and their names corrected in sniff_machine: the label first named as speaker 1 in R11 is a synthesized voice (now speaker 8), and three labels nobody had named are speaker 1. Every figure below that depends on names or on reference voices was run again after that correction; the rows on the 417 transcripts and on CPU cost are from the first run. In the rerun, the figures that do not depend on names came out identical, and R02 alone still gives 93 / 85 / 69%.

| What | Result |
|---|---|
| Sentences cut without diarization (SaT `sat-12l-sm`, 5 recordings, 1846 sentences) | median 2.5 s; 61% are under 3 s (27% of the time) |
| Sentences holding two speakers (20% or more of the words from a second pyannote speaker) | 3.1% of sentences, 11.7% of the time |
| Same on all 417 transcripts, cut on punctuation only | 59% under 3 s; 3.7% of sentences and 13.9% of the time mixed; sentences over 10 s hold 52% of the time, which is why SaT is needed |
| Registered speaker recognised **per sentence**, reference from another video (one person, four recordings, 950 sentences) | Threshold 0.3: 92%; 0.4: 86%; 0.5: 73%. Under 3 s: 91 / 82 / 63%. 3 s and more: 94 / 92 / 88%. By recording: 88 to 96% / 82 to 92% / 66 to 86%. |
| Other people given a name, reference from another video | 1.4% / 0.3% / 0.2% of 10,678 sentence-to-reference comparisons at the same thresholds. Each sentence faces 3 to 8 references: 7.6% / 1.8% / 1.0% of the 1784 sentences pass the threshold of at least one wrong reference. The highest scores (up to 0.73) are sentences of R23 that pyannote gives to the other speaker and that match speaker 1; three of them are long sentences that hold more than one speaker. |
| Unregistered speaker given the name of someone registered **from the same video** (one recording, 4 speakers each removed in turn; two of them have only 38 and 11 sentences) | threshold 0.3: 73–89% of their sentences; 0.4: 25–53%; 0.5: 5–27% |
| Decision taken **per group** of sentences (sentences clustered by voice, group mean compared with the references of other videos; 11 groups in 5 recordings) | Speaker 1's main group in each of four recordings scores 0.80, 0.86, 0.90 and 0.93 against a reference made from a fifth recording. One group stands apart: in R20 the main label splits in two, and the second part (387 s, 17 long sentences) scores 0.54 against speaker 1 and 0.37 against another voice. Leaving it aside, every group scores 0.32 or less against the reference of someone else, the synthesized voice included. |
| Sentences whose audio is mostly not speech. Reported after listening: R20 has long stretches of background music, and clips of other voices that pyannote put under the main label. | 25 of the main label's 212 sentences (236 s of 1078 s) score under 0.3 against speaker 1. They hold a median of 3 words in 4 s, and pyannote finds speech in 31% of their audio, against 66% for the other sentences. The same check on the three other recordings finds 14 to 40 s. Of pyannote's own turns of that label (those over 1 s, 460 s), 5 s score under 0.3. |
| Variant: pauses of more than 1 s between words left out of each sentence's audio | Per sentence: 92 / 85 / 71%, no gain. In R20 the main group grows from 553 s at 0.90 to 849 s at 0.87, and three small groups stay apart (22 to 40 s; 0.00, 0.32 and 0.38 against speaker 1). In R23 the other speaker's group rises from 0.22 to 0.39 against speaker 1's reference. There are more small groups overall (15 against 11), and the highest score against a wrong reference becomes 0.49: a 32 s group of R20 against speaker 7 (0.00 against speaker 1). Speaker 7's reference is a single 5 s sample; the 0.37 of the per-group row is against it too. |
| Sentences grouped by voice with nothing registered, against pyannote (5 recordings, average-linkage clustering, one cut for all) | Per word, which is what a transcript shows: 99, 99, 89, 86 and 86% of the words get pyannote's speaker (99, 98, 94, 91 and 86% with the pauses left out). Per 10 ms frame, the measure of section 3.1: 47 to 80%, because a sentence span also covers the pauses inside it (sentence audio is 9 to 59% longer than pyannote's speech). Where the two disagree either can be wrong: in one recording (R20: see the rows on the per-group decision and on audio that is mostly not speech) pyannote puts 92% of the speech in one speaker and the grouping splits it in two. |
| Cost on CPU only, 34-minute recording | ECAPA on its 340 sentences: 29 s (69× real time). SaT: 80 s. pyannote on CPU would take about 16 minutes at the 2.1× measured in section 3.1. |

What this shows:

- **Per sentence, no threshold fits both cases.** A reference made from an earlier video scores lower (median 0.61 for the right person) than a reference made from the video being processed, where even strangers reach 0.3–0.5. At 0.4 a stranger in the same video is given a registered name a quarter to half of the time; at 0.5 the registered speaker loses 37% of their short sentences in other videos.
- **Scoring a sentence with its neighbours does not fix it.** At 0.4 it adds 1 point of recognition in other videos and raises wrong names from 1 to 3% there and from 5 to 8% in the same video, since neighbours in a conversation are often someone else.
- **Per group, the scores separate widely, now on four recordings:** 0.80 to 0.93 for the right person against 0.32 or less for anyone else. The cost is one extra step, clustering the sentence embeddings, and it brings two things the threshold alone cannot: with nothing registered the user still gets "Speaker A, B, C" to name, and two unregistered guests stay distinct.
- **A group that scores in between is a question for the user, not a name.** The one such group (0.54 for speaker 1, 0.37 for someone else) is 17 long sentences in which pyannote finds speech 43% of the time; the listening report for that recording mentions music, and other voices under that label. So the decision has three outcomes: the name, "is this X?", or an unnamed speaker.
- **Audio that is not the speaker's voice is the weak point of this route.** A sentence's audio runs from its first word to the next sentence. Over music it holds a few words and mostly music, and it scores low against the speaker's own reference; in R20 such sentences form a second group. Leaving out the pauses is undecided: in R20 it merges most of those sentences into the main group, and in R23 it raises the words given pyannote's speaker from 89 to 91% while the other speaker's group moves from 0.22 to 0.39 against speaker 1's reference. Milestone 0 built this into candidate D (Silero VAD, at least 0.5 s of speech per piece of about 6 s), which is not kept (sections 3.6 and 5.3); whether a detector rejects music was not measured separately.
- **It is nine times cheaper than pyannote on CPU** and needs no GPU.
- **Limits of this evidence.** Recognition across videos rests on one person: four recordings against a reference made from a fifth. The five recordings are the ones where speakers had been named. In R20 the truth itself is imperfect, since its main label is reported to hold other voices: some of its misses may be correct. The same-video figures come from one recording. Eight registered voices cannot set a threshold. The naive clustering used here is sensitive to its cut: the recording at 86% of words reaches 93% with another cut, which lowers the other four by 2 to 7 points.

Not handled by this route: a sentence with two speakers gets one label, and overlapping speech is ignored. pyannote's segmentation model exists for those.

Without PyTorch: Milestone 0 ran this route again on ONNX Runtime alone (SaT through wtpsplit without torch, WeSpeaker's ResNet34-LM and Silero VAD in ONNX) as candidate D (section 3.6). It is not kept (section 5.3).

### 3.5 Reported by research for Milestone 0 (2026-12-08)

Each finding below was read on its source page by one agent and checked against the same page by a second one (178 of 199 claims fully supported, 20 partly, 1 contradicted and corrected here). Nothing in this section was run on this machine; section 3.6 holds what was.

| Topic | Finding | Source |
|---|---|---|
| speakrs 0.8.1 (2026-11-23, Apache-2.0) | Rust port of community-1, PLDA and VBx included. Its published error rates match pyannote's, but only for its CUDA and CoreML modes: nothing is published for CPU. On AMD it runs on CPU only: no Vulkan or DirectML, and its AMD route (MIGraphX) is Linux-only and absent from the prebuilt binary. The command line writes RTTM; one vector per speaker exists only through the Rust library. Its 33 MB of model files sit on an ungated Hugging Face repo and are CC-BY-4.0 conversions of pyannote's. | [README](https://github.com/avencera/speakrs/blob/v0.8.1/README.md), [benchmarks](https://github.com/avencera/speakrs/blob/v0.8.1/benchmarks/README.md), [models](https://huggingface.co/avencera/speakrs-models/raw/main/README.md) |
| NeMo-Speech.cpp 0.3.1 (2026-12-02, Apache-2.0) | Prebuilt CPU, CUDA and Vulkan binaries for Windows and Linux. Nemotron 3 Diarization: 107 MB, OpenMDW-1.1 licence (commercial use allowed, licence shipped with it), up to 8 speakers, streaming so any length, no speaker vectors. French is not named in its training data. One user report has its diarization running on a Radeon 780M under Windows; in the same report its Parakeet transcription gave only unknown tokens on Vulkan, while Nemotron 3.5 ASR transcribed French. | [release](https://github.com/NVIDIA/NeMo-Speech.cpp/releases/tag/v0.3.1), [model](https://huggingface.co/nvidia/Nemotron-3-Diarization), [issue 117](https://github.com/NVIDIA/NeMo-Speech.cpp/issues/117) |
| Vibe | Runs Nemotron 3 Diarization through its own Rust crate, not NeMo-Speech.cpp. Patches ggml for old AMD Windows drivers, for starting without a Vulkan loader, and to stop exceptions crossing ggml's C interface (the last log line on 86 failed installs, nearly all Windows). | [config](https://github.com/thewh1teagle/vibe/blob/main/desktop/src/lib/config.ts), [patches](https://github.com/thewh1teagle/vibe/tree/main/server/libs/patches) |
| Sentence route without PyTorch | wtpsplit 2.2.3 runs SaT on ONNX Runtime and does not declare torch (it still pulls transformers, scikit-learn and pandas). WeSpeaker publishes ResNet34-LM as ONNX: the model family inside community-1, 256 values. Silero VAD 6.3 is an ONNX file usable without torch; its pip package requires torch. Silero lists music with voice-like instruments as a known false positive. | [wtpsplit](https://raw.githubusercontent.com/segment-any-text/wtpsplit/main/README.md), [WeSpeaker](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM), [Silero 6.0 notes](https://github.com/snakers4/silero-vad/releases/tag/v6.0) |
| whisper.cpp releases | Still no Vulkan binaries (v1.9.6, 2026-11-23); the request was closed as stale. Fixes for older AMD GPUs on the Windows driver (RDNA1 misclassified, flash attention on wave64-only GPUs) reached whisper.cpp master on 2026-12-07, after v1.9.6. | [b5907](https://github.com/ggml-org/whisper.cpp/releases/tag/b5907), [#3673](https://github.com/ggml-org/whisper.cpp/issues/3673), [llama.cpp #33123](https://github.com/ggml-org/llama.cpp/pull/33123) |
| GPU choice | ggml-vulkan uses integrated and discrete GPUs alike and does not prefer the discrete one. When one GPU appears under two drivers it keeps RADV, but AMD's packaged driver installs a layer that hides RADV, so on this machine ggml saw only AMD's driver and crashed (section 3.6). So the app picks the driver and the device itself. | [ggml-vulkan.cpp](https://github.com/ggml-org/whisper.cpp/blob/master/ggml/src/ggml-vulkan/ggml-vulkan.cpp) |
| Language | whisper-server takes "auto" or one language, not a list, so it cannot be told "French or English". A first request with `detect_language` returns after detection (on the first 30 s); the real request then fixes the language. | [server.cpp](https://github.com/ggml-org/whisper.cpp/blob/master/examples/server/server.cpp) |
| Turbo | ggml-large-v3-turbo is 1.6 GB (q8_0: 874 MB, q5_0: 574 MB). DTW word times need flash attention off (`-nfa`), as the current flags already do. | [model list](https://huggingface.co/api/models/ggerganov/whisper.cpp/tree/main) |
| Signing as an individual in France | Azure Artifact Signing: individuals only in the USA and Canada. Certificates issued to a person (OV/IV): Certum from €209, SSL.com IV $129 a year plus a cloud signing plan from $20 a month for 20 signatures; the key must live in a hardware or cloud module. EV is for organisations and no longer skips SmartScreen (since 2024). An OV-signed app still shows a SmartScreen prompt until its reputation builds ("several weeks", "hundreds of clean installs"). Unsigned: "Windows protected your PC", and Smart App Control can block it outright. Microsoft Store: free individual account, and the Store signs MSIX packages itself; EXE or MSI submissions must already be signed. SignPath Foundation and Certum Open Source (€49) are for open-source projects only. | [Artifact Signing](https://learn.microsoft.com/en-us/azure/artifact-signing/quickstart), [SmartScreen](https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/smartscreen-reputation), [Certum](https://shop.certum.eu/standard-code-signing-in-the-cloud.html), [SSL.com](https://www.ssl.com/guide/esigner-pricing-for-code-signing/), [Store policies](https://learn.microsoft.com/en-us/windows/apps/publish/store-policies), [SignPath](https://signpath.org/terms) |
| Licences in a closed app | Everything planned may ship with its notices. ffmpeg: an LGPL build (BtbN's "lgpl" builds are LGPLv3), its licence, the exact source hosted alongside, and no ban on reverse engineering in the app's terms. CC-BY-4.0 models (community-1, WeSpeaker, the speakrs conversions): credit, licence link, a "modified" notice, and no restriction placed on the files. Nemotron 3 Diarization: ship the OpenMDW licence. numpy's wheels also carry OpenBLAS and libgfortran (GPL with the runtime exception); certifi, pulled by requests, is MPL-2.0. | [ffmpeg](https://ffmpeg.org/legal.html), [BtbN](https://raw.githubusercontent.com/BtbN/FFmpeg-Builds/master/README.md), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.txt), [OpenMDW](https://openmdw.ai/license/1-1/) |

### 3.6 Measured in Milestone 0 (2026-12-08)

All runs went one at a time on this machine's own drivers (Mesa RADV 23.2.1 and AMD's packaged Vulkan driver, vulkan-amdgpu-pro 24.10; HIP in its ROCm image), each started only when the CPU was under 10% and the GPU under 20% busy. There were 186 runs, none overlapping and none failed except the expected crash below; then 11 more of speakrs on tuning recordings, one of them beside Whisper on purpose and the last started by hand, outside the gate. Independent scripts recomputed every figure from the raw outputs. Scripts: [spikes/2026-12-08_m0_whisper/](spikes/2026-12-08_m0_whisper/), [spikes/2026-12-08_m0_diarization/](spikes/2026-12-08_m0_diarization/) (with the rules fixed before the test-set runs, and where practice differed from them) and [spikes/2026-12-08_m0_measure/](spikes/2026-12-08_m0_measure/) (the driver and the tables).

**Transcription: `whisper-server` on the 12-minute sample** (736 s, French). Seconds per request with the model loaded (the second of two; one request where marked), times real time, and the memory the model takes on the device that holds it, at its peak (GiB: the kernel's byte counters divided by 1024³, the unit card sizes use):

| | large-v3 | large-v3-turbo | turbo, q8_0 |
|---|---|---|---|
| HIP, the ROCm image (reference) | 54.4 s, **13.5×**, 5.0 GiB | 18.8 s, 39×, 2.4 GiB | 17.2 s, 43×, 1.8 GiB |
| Vulkan, RX 7900 GRE, RADV | 92.1 s, **8.0×**, 4.6 GiB | 28.9 s, 25×, 2.1 GiB | 26.7 s, 28×, 1.3 GiB |
| Vulkan, RX 7900 GRE, AMD's driver, cooperative-matrix shaders off | 86.0 s, **8.6×**, 4.7 GiB | 27.0 s, 27×, 2.1 GiB | 26.3 s, 28×, 1.5 GiB |
| Vulkan, the integrated Radeon (2 compute units), RADV | 997 s, 0.7× (one request), 4.6 GiB shared | 331 s, 2.2×, 2.1 GiB shared | 295 s, 2.5×, 1.4 GiB shared |
| CPU only, 8 threads | 443 s, 1.7× (one request) | 251 s, 2.9× (one request) | 195 s, 3.8× (one request) |

- **It works on the discrete GPU, with every word timed, once the driver and the device are chosen.** Every configuration that ran returned French with a DTW time on every word, and two requests in a row gave the same words and times.
- **With nothing set, it crashes on the first request on Linux.** AMD's driver installs a layer that hides RADV, and that driver aborts while compiling ggml's cooperative-matrix shader (a backtrace taken during the build shows the abort inside the driver; the runs show only the abort). Turning those shaders off (`GGML_VK_DISABLE_COOPMAT=1`) or selecting RADV avoids it. NeMo-Speech.cpp, also built on ggml, crashes the same way. AMD's Windows driver does not crash (Windows + AMD, below). Failure can also be silent: a wrong device index, or no usable Vulkan device, still answers on the CPU without an error. And device numbers count positions in a list whose order depends on the Vulkan layers installed: Mesa's device-select layer puts the boot GPU first, and without it RADV lists the integrated GPU first. So the engine supervisor chooses the driver and the device itself, and checks in the server's log which device holds the model.
- **With large-v3, Vulkan is 1.6 to 1.7 times slower than HIP here**, against 1.46 in section 3.1; with turbo and its q8_0, 1.4 to 1.6 times. That earlier run used Mesa 25.2.8 in a container and a build tuned to this CPU. Today's used the host's older Mesa or AMD's driver, the portable build, and no matrix cores (RADV 23.2 exposes none on this GPU, and AMD's Linux driver must have them off). Whether the container used them was not recorded, and the causes were not separated.
- **The text stays within the proposed 15%.** Against HIP large-v3, after lower-casing and removing punctuation, Vulkan large-v3 leaves 6.5% (RADV) and 9.1% (AMD's driver) of HIP's words unmatched, with word error rates of 8.2% and 11.4%. The CPU build leaves 6.9% (9.6%). HIP against itself: 0. Turbo differs from HIP large-v3 by 7.5 to 9.9% (10.7 to 13.5%). HIP turbo q8_0 differs by 13.7% (16.6%), mostly dropped words. Two backends running large-v3 differ from each other by 4.5 to 9.1% of words (7.4 to 11.4%); on one backend, turbo differs from large-v3 by 7.4 to 9.9% (11.5 to 14.2%; HIP's q8_0, above, aside), a little more by word error rate. Neither difference says which transcript is right, so this comparison cannot say whether turbo is worse: that needs a hand-corrected transcript.
- **Word times:** on Vulkan, large-v3's DTW start is within 100 ms of HIP's for 91 to 92% of matched words (median difference 0). Turbo's are within 100 ms of HIP large-v3's for 78 to 80% (median 60 ms; turbo on the CPU: 77%, median 80 ms): a different model with different alignment heads, and no truth to say which is closer.
- **A small integrated GPU is slower than the CPU.** This 2-unit Radeon runs turbo q8_0 at 2.5× against 3.8× on the CPU. Larger integrated GPUs (12-unit 780M and the like) are unmeasured.

**Diarization: 30 test recordings** (1067 minutes, 1 to 6 speakers, one recording of several hours) against the stored pyannote community-1 results. NeMo's preset (offline) was chosen on 20 other recordings before any test run; D was tuned on those 20. Medians:

| | A. speakrs, CPU | B. NeMo, Vulkan (offline preset) | D. sentences, CPU | Baseline: one speaker for everything |
|---|---|---|---|---|
| Frames with the reference's speaker (proposed pass: 90%) | **97.1%** | 83.4% | 87.2% | 83.6% |
| Words with the reference's speaker | 98.9% | 95.2% | 94.6% | 90.1% |
| Other speakers' speech: frames / words (the 23 recordings where they hold 5% or more) | 94.7% / 95.7% | 73.1% / 78.1% | 46.9% / 72.1% | 0 / 0 |
| Same speaker count, counting labels that hold 2% or more of the speech (proposed pass: 24 of 30) | **25** | 11 | 9 | 5 |
| Speed, overall (proposed pass: 10× real time) | 4.9× | **502×** (CPU: 42×; integrated GPU: 23× on 5 recordings) | 31× | |
| Failures | none | none | none | |

- **No candidate passes everything.** A passes the two measured quality criteria (frames and speaker count; the listening is still to do) and fails speed. B passes speed and fails the speaker count and the frames. D fails both quality criteria; the frames one by construction, since its turns cover only the speech inside sentences.
- **What agreement with the reference can and cannot say.** speakrs ports pyannote's pipeline, so its 97.1% (against a noise floor of 98.66% between two runs of pyannote itself, on one 12-minute sample) mostly measures how faithful the port is. D uses the same embedding network as pyannote; NeMo shares nothing with it. Words are an easy score: the baseline that gives everything to one speaker already reaches 90.1%. The engines compared with each other: B and D agree on the speaker count on 21 of 30 recordings, A and B on 10. On 16 recordings A finds the reference's count while B and D both find fewer, mostly by giving a minority speaker's turns to the main speaker (R06, R07, R09, R12, R18 among others). Either B and D merge different people, or pyannote and speakrs split one. Listening settled it (below): mostly, pyannote and speakrs split one person.
- **Where B loses frames:** mostly at speech boundaries. It marks 10.6% more speech than the reference (A: 0.1%), and on frames where both hear speech it gives the reference's speaker 94.8% of the time (A: 98.9%).
- **B is nearly the same on every device.** On the same 5 recordings its output is identical on the dGPU and the integrated GPU under RADV; under AMD's driver 99.3 to 99.99% of frames agree, on the CPU 96.2 to 99.99%. Over all 30 the CPU agrees with Vulkan on a median 99.9% of frames, and finds the reference's speaker count on 12 recordings instead of 11. Speeds on those 5: 455× with AMD's driver, 444× with RADV, 42× on CPU, 23× on the integrated GPU. On Linux, AMD's driver needs the cooperative-matrix shaders off here too: it aborted without them during the build, and every timed run on it had them off. B held 7.8 GiB of RAM on the recording of several hours, under 1 GiB on the others.
- **A's 4.9× is one pass of its command line**, giving exclusive turns only, no overlapping speech and no speaker vectors. It starts 8 threads and keeps about 4.6 of the 16 hardware threads busy. Neither thread setting its binary names helped: `MATMUL_NUM_THREADS` at 8 or 16 (5.0× on two tuning recordings) and `SPEAKRS_AHC_THREADS` at 16 (4.8× on one), same labels each time. It held 3.6 GiB of RAM at its peak on the recording of several hours, 0.4 to 0.5 GiB on the others.
- **A can run beside Whisper.** On a tuning recording, speakrs ran at 4.6× while Whisper turbo worked on the GPU, against 4.9× alone on the same recording (191.9 s against 176.8 s, 8% slower). Whisper's requests took 32 to 34 s during that time and 32 s once speakrs had stopped. In the earlier session the same configuration took 28.9 s, a difference between sessions that was not explained. So on a machine with a GPU, diarization on the CPU can overlap transcription: for an hour of video, about 13 minutes for speakrs beside Whisper against 7.5 for Whisper large-v3 (measured alone), not the sum.
- **Limits.** D reads the stored transcript, so its time excludes transcription, and the words score favours it; it was designed on five of these recordings (section 3.4) and tuned over 32 configurations, while A ran at its defaults and B at its defaults apart from the choice of its offline preset. R06 was used for smoke tests before the rules were fixed.

**Listening, and scores against people** (2026-12-08, after the runs). The owner listened to the minority labels of those 16 recordings and annotated who each label is, for 20 test recordings, in the database; five labels the database leaves open come from the listening notes, and one label that mixes two voices is left out. In R06, R07, R09, R10 and R12 every pyannote label is the main person (person 1). In R18 and R26 two minority labels each are person 1 too, in R25 and R28 one, and the others are guests: one in R08 and in R18, three in R25, four in R26, two and the mixed label in R28. So pyannote, and speakrs, which reproduces it, split person 1 in 9 of the 16 recordings; NeMo and D did not. Scored against people instead of labels, on the 20 annotated recordings ([persons_eval.py](spikes/2026-12-08_m0_diarization/persons_eval.py)):

| | A. speakrs | B. NeMo | D. sentences |
|---|---|---|---|
| Labels for the right number of people | 6 of 20 | 15 of 20 | 16 of 20 |
| Extra labels (one person split in two or more) | 16 | 1 | 1 |
| People holding 2% or more of the speech with under half their words in a label of their own | 0 | 5 | 5 |
| Other people's words in a label that is mostly theirs | 99.3% | 94.4% | 95.2% |
| ... in person 1's label / in another person's label / in no label | 0.4 / 0.4 / 0% | 2.5 / 2.5 / 0.6% | 2.8 / 2.0 / 0% |
| ... in person 1's label, on the 19 recordings that have person 1 | 0.6% | 4.1% | 4.5% |
| Naming person 1, registered from the other recordings (threshold 0.6): person 1's words named person 1 | 99.9% | 99.6% | 99.4% |
| Naming a guest registered from the first half of a recording, in its second half (7 guests, 7,648 words, most of them in two recordings): guest's words named the guest | 99.5% | 94.4% | 96.3% |
| ... guest's words named person 1 / other people's words named the guest | 0.2% / 0.26% | 1.9% / 1.35% | 1.7% / 1.09% |

- **Splits cost little once a voice is registered; merges are what naming cannot undo.** Every part of person 1 that speakrs split off still matched person 1's voice. NeMo and D keep fewer of other people's words in a label of their own.
- **The guest test is small and misses the hardest cases.** It can only register guests who speak in a recording's first half, and the guests whose words NeMo and D put under person 1 mostly speak late. At threshold 0.5 every engine confuses two registered guests of one recording, so only 0.6 and above are usable.
- **The word rows use the stored word times,** computed with sniff_machine's formula. That formula places about 2% of words more than 0.5 s off, mostly the first words after a pause, where turns often change (section 9, M1 status). The frame rows do not use word times. The listening behind decision 6 is not affected.
- **These numbers still lean toward speakrs.** The truth is pyannote's turns with a person per label, and speakrs reproduces those turns. A check of the disputed audio with the same embedding network found that of the 466 words NeMo gives to person 1 against the truth, 219 sound like person 1 (pyannote is wrong there), 26 sound like the other person, 23 are undecided, and 198 cannot be judged (192 in pieces under 1 s, 6 in no disputed piece); for speakrs, 73 words where it shares pyannote's mistake were never charged. So the gap is real in direction and smaller than the table shows, by an unknown amount.
- **Listening of the disputed stretches.** The owner listened to 14 stretches of 0.8 to 3.2 s where NeMo said person 1 and pyannote a guest (the 8 of 2 s or more, and 6 shorter ones), in R23, R24, R08, R28 and R13. Person 1 was speaking in every one: in 5 talking over the guest (NeMo marked both voices there), in 4 a short reply inside a guest's long turn, in 3 with an unusual voice (deeper, higher, far from the microphone), and 2 plain mislabels. pyannote and speakrs gave each of them to the guest. The other direction was heard on 2026-12-09, asking whose words: of the 26 + 23 words above, the 23 undecided are person 1's, and the 26 lie in 4 overlaps whose words are the guest's (20) or both voices' (6); two of those overlaps are stretches above (R13 08:20, R24 28:15). Where pyannote and speakrs give person 1 words the voice check gives a guest, 50 of the 65 words heard are not person 1's. In R22 the owner heard NeMo's person in 7 of 15 disputed stretches, pyannote's in 2, both in 5, and in 1 pyannote's and a third person. In a 2 h 52 min recording with 12 pyannote labels, NeMo (8 at most) put voices under other voices' labels on RADV in all 5 such stretches heard; its labels there differ by GPU path. The note [NOTE_pyannote_vs_nemo.md](spikes/2026-12-08_m0_diarization/NOTE_pyannote_vs_nemo.md) draws the consequences for sniff_machine.
- **Overlapped speech: the turn already running keeps it** (heard on 2026-12-09). Where two of NeMo's turns overlap, the transcript needs one speaker per word. Milestone 0's scores gave an overlapped instant to the turn that started last ([score.py](spikes/2026-12-08_m0_diarization/score.py)). The owner was asked whose words 26 overlaps hold. They were drawn both where pyannote sides with that rule and where it does not, both for a short turn inside a longer one and for a second turn that outlasts the first. 20 held one person's words; one more is left out, because NeMo's newer label there holds two people. In those 20, the turn already running has the words in 17 (148 of 163 words), the turn that started last in 2 (12 words), pyannote in 10 (82), and a voice check at each word in 12 (79). With the 8 overlaps of the earlier listening that settled whose words, the turn already running is right in 24 of 28 and the latest start in 3. It holds in each kind of overlap. Where the second turn outlasts the first, it also beats the voice check (6 of 7 against 3), so attaching words needs no voice step. 5 of the 26 hold both people's words, mostly the running speaker first; one speaker per instant cannot place that switch. So the core gives an overlapped instant to the turn already running (section 5.5).
- The scores without a model of their own: the reference's labels give person 1 100.0% and keep 100.0% of other people's words, by construction, so they are not a result.

**Voices.** pyannote's own vector per speaker, against the older ECAPA embeddings (leave one recording out: 4 same-person comparisons, all of one person in four recordings against samples from a fifth, and 78 different-person comparisons): the same person scores 0.87–0.96 with pyannote's vectors and 0.79–0.92 with ECAPA; the highest different-person score is 0.43 and 0.38. Both rank the right person first in 4 of 4. No difference is measurable with one person, so `/embed` is not needed on that ground. And WeSpeaker's ResNet34-LM in ONNX, fed the same audio features, reproduces pyannote's stored vectors (cosine 0.94–0.997 for the same label, 0.48 at most across labels), so a vector per speaker can be computed without PyTorch from any engine's turns. Computed from speakrs's turns or Nemotron's (5 tuning recordings, 11 labels each), these vectors match pyannote's stored vector of the same speaker as well as when computed from pyannote's own turns: cosine 0.939–0.997 for speakrs (median 0.982), 0.966–0.998 for Nemotron (median 0.987) and 0.940–0.997 from the reference's turns (median 0.984), against 0.49 at most for other speakers. Script: [vectors_on_turns.py](spikes/2026-12-08_m0_diarization/vectors_on_turns.py).

**Windows + AMD** (2026-12-08, after the Linux runs, and a second session on 2026-12-09). This machine's Windows partition (Windows 11 25H2, build 26200): the same RX 7900 GRE under AMD's Windows driver (32.0.32029.2010, read in the second session), the CI build of whisper.cpp 140136e, and NeMo-Speech.cpp 0.3.1's prebuilt binaries. The runs were made by hand, one or two per setting, outside the gate above. The figures were recomputed from the saved outputs with the metrics of the Linux scripts (the comparison scripts are kept under the ignored `local/` folder); run on the stored Linux outputs, they first reproduced the Linux tables exactly.
- **The Whisper engine works with AMD's driver as it is, faster than on Linux.** The driver reports `KHR_coopmat_m1` matrix cores (on Linux, `KHR_coopmat`) and does not crash with ggml's cooperative-matrix shaders on. large-v3 on the sample, server started by hand: 73.6 s, then 70.1 s, 10.0 to 10.5× (Linux: 8.0 to 8.6×). With the shaders off, through the core (one run, timed by the core rather than by curl): 80.2 s, 9.2×. So turning them off costs about 6 to 10 s here, 9 to 14%. In the second session the core, with them on, took 68.5 s (10.7×), and the server started by hand 69.2 and 70.9 s. All five runs with them on, over both sessions (four by hand, one through the core), gave the same words and word times. GPU memory was not measured.
- **Its text passes the criteria; which setting is more accurate cannot be said.** Every word has a DTW time, and two requests gave the same words and times. Against HIP, with the shaders on 7.8% of words are unmatched (word error rate 10.3%), and off 8.1% (11.0%); DTW starts are within 100 ms for 91.4% and 90.1% of matched words. There is no run of repeated words and no temperature fallback, and the largest differences from HIP are the size other backends show. The two settings differ from each other by 8.3% of words, as two backends do. With the shaders on, the distance to the other runs reaches 9.7% (12.9%), just above the 4.5 to 9.1% two backends showed on Linux. Its word confidences are lower than those of every run without matrix cores and close to HIP's (median 0.988; HIP 0.990; the others 0.996 to 0.997). In one hard stretch (312 to 326 s) it writes a few more words than the other runs, at a lower confidence. Only a hand-corrected transcript can rank the settings.
- **Same build, different driver, different words.** Windows does not give the words of the same build on Linux under RADV: 5.4% of words differ with the shaders off, 9.1% with them on. RADV gave identical words across two builds and two GPUs. The Linux run closest to Windows with the shaders off is AMD's Linux driver with them off (2.7%).
- **NeMo gives the same speakers as on Linux.** On the sample, its GPU run agrees with Linux RADV on 99.92% of 10 ms frames and on 100% of those where both hear speech: the same 3 speakers, edges moved by 10 to 20 ms. It took 1.8 s on the GPU (409×; Linux recordings of similar length: 436 to 454×) and 16.4 s on the CPU (45×). The CPU runs of both systems differ from both GPUs the same way (one extra 3.6 s segment) and agree with each other on 99.96% of frames: that difference comes from the CPU, not from Windows. Whether the shaders were on during NeMo's GPU run was not recorded. The integrated GPU was not run.

**NeMo-Speech.cpp's command line, probed for the core** (2026-12-09, Linux, nemo-speech 0.3.1; Windows in section 9's M2 status). Each probe ran alone.
- **One process per job reproduces Milestone 0.** `diarize` run in the project folder with a settings file, `--preset v3-offline` and `--device vulkan:N` or `cpu` gave M0's sample result byte for byte (142 turns, 3 speakers), twice. The default preset is a streaming one, 6.6× slower on the CPU, so the core always names `v3-offline`.
- **It never falls back on its own.** No usable GPU, or a device number past the end, exits 1 within 0.1 s with no output. With the global `--json`, its last line on stderr is a JSON error with a type (`runtime_error`, `missing_model`, `invalid_argument`). A missing model exits 3, a bad option 2, unreadable audio 1. `--verbose` echoes the device asked, not the one used. So whether the GPU ran is read from the speed, and on Linux from the GPU time the kernel counts for the process.
- **AMD's Linux driver aborts it as it does Whisper.** With the cooperative-matrix shaders on, NeMo is killed by SIGABRT 0.7 to 6.5 s in, with no JSON line; with them off it works. Decision 9 applies to NeMo as it is.
- **Paths, files and settings.** The output names the input by its absolute path, even when given a bare name, and is written to a `.tmp` file, then renamed. SIGTERM ends it at once, with no partial output. The settings file's reader decodes no escapes: a model path in raw UTF-8, accents and kanji included, works, and a relative one is read from the working folder. `NEMO_SPEECH_*` variables override the settings file, and a model it does not find is downloaded. The core therefore removes those variables and always passes a verified model.
- **Devices.** `doctor --json` with `--verbose` prints the same `ggml_vulkan:` lines as `whisper-server`. With no usable GPU it exits 1: an empty list, not a failure. Here both engines list the same four devices, with the same names and drivers. `--device cpu` still opens the GPUs. Hiding the Vulkan drivers behind a driver file that does not exist gives the same turns at the same speed, opens no GPU and takes 281 MB of RAM at the peak instead of 403 MB.
- **The two-voice test file** (`core/tests/fixtures/two_voices.mp3`: two public-domain recordings joined, the voice changing at 4.85 and 30.75 s). On the CPU, on RADV, and on AMD's driver with the shaders off, NeMo finds 2 speakers. Each change of speaker, taken at the middle of the pause between their turns, falls within 0.1 s of a join; the turns themselves stop 0.2 to 0.4 s short of it. The two GPU paths give the same file; the CPU moves one edge by 10 ms. A run took 0.25 s on the GPU and 0.7 s on the CPU.

## 4. What carries over from sniff_machine

| From sniff_machine | Use here |
|---|---|
| Request parameters and `whisper_words()` in [helpers/whisper_client.py](../sniff_machine/helpers/whisper_client.py) (lines 69–162) | The request is kept as is, and so is the sanity check. The VAD/DTW time correction is replaced: it moved the first words after a removed pause too early ([NOTE_vad_word_times.md](spikes/2026-12-08_m0_whisper/NOTE_vad_word_times.md)). |
| Server flags in [helpers/whisper_amd_server.py](../sniff_machine/helpers/whisper_amd_server.py) (lines 45–48) | Same flags for the Vulkan `whisper-server` sidecar (measured above) |
| `pyannote_result_to_turns()` in [helpers/pyannote_client.py](../sniff_machine/helpers/pyannote_client.py) (lines 68–107) | Kept as is: turns, exclusive turns, overlap |
| The Flask server written inside [helpers/pyannote_amd_server.py](../sniff_machine/helpers/pyannote_amd_server.py) | Its JSON answer becomes the `/diarize` contract. The script itself runs without Docker in the optional PyTorch pack. ([helpers/speechbrain_amd_server.py](../sniff_machine/helpers/speechbrain_amd_server.py) served `/embed`, which is dropped: section 5.2.) |
| [helpers/speakers.py](../sniff_machine/helpers/speakers.py): clean turns, mean voice, best match, grouping | The voice library: numpy only |
| [helpers/transcripts.py](../sniff_machine/helpers/transcripts.py): speaker runs, sentences, paragraphs | The transcript model the UI and the LLM read |
| [helpers/ffmpeg.py](../sniff_machine/helpers/ffmpeg.py) | Audio extraction to 16 kHz mono |
| `chat_json()` in [helpers/vllm_client.py](../sniff_machine/helpers/vllm_client.py) | The LLM client. It posts a JSON schema as `response_format` to `/v1/chat/completions`, which `llama-server` documents. It also sends vLLM's `chat_template_kwargs`: to check against `llama-server`. |
| The control panel's transcript player | Reference for the UI, rewritten |
| The cache: 417 diarizations, 397 chaptered transcripts, named speakers | Evaluation sets for Milestones 0 and 4 |
| The Docker model servers | **Not shipped.** They stay usable as a remote backend: an engine is a URL, so the app can point at the sniff_machine servers on the LAN. |

These modules cannot be imported as they are: `speakers.py`, `transcripts.py` and the clients import the database layer (`helpers.database`, `helpers.tables`, `helpers.health`, `helpers.uploads`). What ports is their pure functions. Extracting them, with their tests, is part of M1.

Not carried over: the central SQLite database and its migrations, the supervisor and multi-machine launchers, yt-dlp downloading, the job files. The app works on one local video at a time.

To change: the language is fixed to `fr` in `wav_to_whisper_result()`. The app needs French and English: a first request that only detects the language, the French or English score kept, then the transcription with that language fixed (section 3.5), and a selector to correct it.

### 4.1 Would NVIDIA copies of the containers be enough?

On Linux, yes for the mechanics: a CUDA base image, `-DGGML_CUDA=ON` in place of the HIP build, the CUDA PyTorch image for pyannote and SpeechBrain, and `--gpus all` in place of `/dev/kfd` and `/dev/dri`. The user must then install Docker Engine and the NVIDIA Container Toolkit.

On Windows, Docker Desktop passes NVIDIA GPUs through WSL2. It does not pass AMD GPUs to these containers: `/dev/kfd` does not exist there, and AMD's own WSL route is a technology preview that needs ROCm installed inside the Linux distribution.

| | NVIDIA | AMD |
|---|---|---|
| Linux, Docker | works (Docker + NVIDIA toolkit to install) | works today |
| Windows, Docker Desktop | works (Docker Desktop, WSL2, virtualisation to enable) | **no** |

Publishing prebuilt images would remove the local build and the Hugging Face token, not Docker itself nor the multi-gigabyte pulls. So the containers are worth keeping for you and for anyone running a server, reachable from the app by URL, and are not the way to reach youtubers.

## 5. Architecture

```
 Desktop app (one installer)
 ┌─────────────────────────────────────────────────────────────────────────┐
 │ UI: web front-end in a native window (Tauri 2)                          │
 │   import · progress · transcript editor · chapters · cuts · export      │
 │        │ localhost HTTP + server-sent events                            │
 │ Core: Python, no PyTorch                                                │
 │   pipeline steps · project store · voice library · model manager        │
 │   hardware detection · engine supervisor · exports                      │
 │        │ starts ONE GPU engine at a time on 127.0.0.1:<free port>,      │
 │        │ reads its progress lines, stops it to free the GPU memory      │
 │ Engines: child processes, each behind an HTTP contract                  │
 │   ffmpeg │ ASR: whisper-server (Vulkan) │ diarization │ LLM: llama-server│
 └─────────────────────────────────────────────────────────────────────────┘
   An engine is a URL: a local sidecar by default, a remote server if set.
```

### 5.1 Components

- **Shell (Tauri 2).** Native window, file dialogs, drag and drop with real paths, installer, updater. It bundles the core and the engines as sidecars.
- **Core (Python package).** Embedded with a standalone CPython and pinned wheels: `requests`, `numpy`, `flask`, and for the voice vectors (section 5.2) `onnxruntime`, `kaldi-native-fbank` and `soundfile`. About 60–80 MB plus about 57 MB for those three, with onnxruntime's unused dependencies (sympy alone is 52 MB) left out of the pinned set; no PyTorch. It serves the local API the UI calls and runs the pipeline. Python is chosen because the reusable code is Python; the user never sees it.
- **Engines.** Each is a process with an HTTP contract, a `/health`, and progress lines on stdout. The core starts one, uses it, stops it. Stopping the process is what guarantees the GPU memory is returned. sniff_machine notes that SpeechBrain ran out of memory next to two Whisper servers on 16 GB. One GPU engine runs at a time. An engine that runs on the CPU only can run beside it: speakrs lost about 8% of its speed next to Whisper on the GPU (section 3.6), so diarization overlaps transcription. A command-line engine (speakrs, or Nemotron without `nemo-speech serve`) is wrapped by the core instead, which answers `/diarize` from the turns it writes (section 5.2).
- **GPU selection.** Measured in section 3.6: with nothing set, AMD's own Vulkan driver crashes the Whisper engine, the device order depends on the Vulkan layers installed, and a wrong choice falls back to the CPU without an error. So the supervisor chooses the driver and the device for every GPU engine: by PCI id where Mesa's device-select layer exists, by index otherwise. A GPU on AMD's driver that reports matrix cores is tried on Windows with ggml's cooperative-matrix shaders on, then with `GGML_VK_DISABLE_COOPMAT=1`, and elsewhere with the latter only: the shaders run on Windows and abort on Linux (section 3.6). The supervisor checks in the engine's log that the model sits on the chosen device, and sends a warm-up request before it trusts the device. If an attempt fails then or during the run, the next one takes over: the same GPU with the shaders off, the other driver, then the CPU. The diagnostics page says what ran where.
- **Model manager.** A manifest file lists each model: URL, size, sha256, licence, attribution text, minimum GPU memory. Downloads resume and are verified. Adding a model is one entry in the manifest.

### 5.2 Engine contracts

| Contract | Answer | Default engine | Alternatives behind the same contract |
|---|---|---|---|
| `POST /inference` (wav) | whisper.cpp `verbose_json` | `whisper-server` built with Vulkan, one build per OS | a CUDA build for NVIDIA if Vulkan proves too slow; the sniff_machine HIP server by URL; NeMo-Speech.cpp's Nemotron 3.5 ASR through an adapter |
| `POST /diarize` (wav) | `{diarization, exclusive_diarization, speaker_embeddings, duration, model}` as today; with speakrs or Nemotron the core builds it from the engine's turns and computes `speaker_embeddings` itself (below); speakrs's overlapping turns need a second pass without `--exclusive`, not timed | NeMo-Speech.cpp's Nemotron (its command line, one process per job, below) on Vulkan, or on the CPU without a usable GPU (decision 6, section 10) | speakrs's command line on the CPU; pyannote + PyTorch pack; the sniff_machine server by URL |
| `POST /v1/chat/completions` | OpenAI-compatible, JSON-schema output | `llama-server` (Vulkan build published upstream) | any OpenAI-compatible URL; a cloud API if the user enters a key |

`/embed` (SpeechBrain) is dropped. Milestone 0 found no measurable difference between pyannote's own speaker vectors and ECAPA's on the labelled set (4 same-person comparisons, all of one person), and candidate D is not kept (section 5.3). Neither speakrs's command line nor Nemotron gives a vector per speaker, so the core computes it from the engine's turns: the WeSpeaker ResNet34-LM model in ONNX, fed pyannote's audio features, reproduces pyannote's stored vectors without PyTorch (section 3.6). They match pyannote's stored vectors as well when the turns come from speakrs or Nemotron (section 3.6); recognising people across videos with them is checked at the start of M2 (section 9).

**Speakers in the core** (branch `m2`, section 9). The core runs Nemotron through `nemo-speech diarize`, one process per job, not through `nemo-speech serve`. The command line has no port to find, no upload cap (`serve` takes 512 MiB by default, about 4.6 hours of WAV) and no 30 s socket timeout. At 400 to 500× real time a job takes seconds, so a resident server would save only the load of a 107 MB model. Its exit returns the GPU memory. The step runs after the transcription, once `whisper-server` has stopped: one GPU engine at a time.
- **Devices.** The ladder is Whisper's (section 5.1): the discrete GPUs as `nemo-speech doctor` lists them, AMD's driver with the cooperative-matrix shaders on and then off on Windows and off only elsewhere, then the CPU. With `--device gpu:N` NeMo gets the GPU that is Whisper's `gpu:N`, matched by name, driver and rank, since the two engines number devices differently. When NeMo does not list that GPU, it gets the CPU, with a warning. `local-transcribe devices` shows where speakers are found for each `gpu:N`.
- **Checks on an attempt.** doctor's device lines are checked against its JSON; when they differ, the run warns and uses the JSON, with the drivers unknown. An attempt fails when NeMo exits with an error or a signal, when its output is not turns inside the audio, or when it runs past 120 s plus a tenth of the audio's length on a GPU (half on the CPU). Its reason comes from NeMo's JSON error line when there is one. A discrete GPU under 100× real time on 10 minutes or more is warned as probably not the GPU. On Linux the record keeps the GPU time the kernel counted for the process.
- **Failures.** A failed attempt gives way to the next. When the last one fails, or nemo-speech cannot be run or is not installed, or the model cannot be downloaded, the run still writes the transcript and the subtitles. It then ends normally, without speakers, with one `no speakers:` warning. `--no-speakers` skips the step.
- **Warnings.** Nemotron tells at most 8 speakers apart, so at 8 the run warns that some people may share a speaker. Before the first attempt, the run warns when the audio's length needs more memory than is free (about 0.5 GiB plus 1.1 GiB per hour of audio).

### 5.3 Diarization candidates

| Candidate | For | Against |
|---|---|---|
| A. speakrs (community-1 pipeline in Rust) | Measured: closest to the reference by far (97.1% of frames, same speaker count on 25 of 30), which measures how faithfully it ports pyannote rather than accuracy; no failure; 3.6 GiB of RAM at most, on a recording of several hours. Prebuilt binary that needs only the C library. No PyTorch, no token, 33 MB of ungated weights. | Measured: 4.9× real time on CPU, under the proposed 10×; it keeps about 4.6 of the 16 hardware threads busy, and neither thread setting in its binary helped. On AMD, CPU only (section 3.5). Young project. The command line gives no vectors and no overlapping speech in exclusive mode. Its agreement with the reference is partly agreement with itself (same models). |
| B. Nemotron 3 Diarization in NeMo-Speech.cpp | Measured: 502× real time on the GPU, 42× on CPU, 23× on a small integrated GPU, nearly the same labels on all of them (identical on the two RADV devices), no failure (several hours of audio in under a minute). Prebuilt for Windows and Linux. Vibe ships the same model through its own runtime. | Measured: finds fewer speakers than the reference (same count on 11 of 30), often giving a minority speaker's turns to the main one, and marks 10% more speech. 7.8 GiB of RAM on the recording of several hours. At most 8 speakers. No speaker vectors. AMD's driver needs the same workaround as Whisper. |
| C. pyannote + PyTorch, downloaded on demand | Known quality: it is the reference. Server script already written. | 1.6–3 GB per GPU vendor. Windows + AMD limited to RX 7000/9000 on Windows 11 25H2. 2.1× real time on CPU. Not rerun in Milestone 0: it is the reference. |
| D. No diarization model: SaT sentences, one voice embedding per sentence, sentences grouped by voice, groups named from the registered voices | Measured: 31× real time on CPU, no GPU, no PyTorch (ONNX models). | Measured: lowest on other speakers' speech (46.9% of frames), same speaker count on 9 of 30, and its frames cannot reach 90% by construction. Needs the transcript first. |

Outcome of Milestone 0: D is not kept, and B is the default (decision 6, section 10). The listening showed that the extra speakers A finds are mostly the main person split off, and that in every disputed stretch checked, where B seemed to put a guest's speech under the main speaker, the main speaker was speaking, and pyannote (with A) was wrong wherever there was no overlap (section 3.6). B is also 100 times faster and prebuilt for Windows. A stays as an option on the CPU, and C as an optional "reference" pack (pyannote itself) where it is supported. The other direction, heard at the start of M2, found the words B gives to the wrong person there only in overlapped speech (section 3.6). Open: on one long recording where pyannote has 12 labels (people not yet named), B returned its maximum of 8: 4 small labels got no label of their own, and on one GPU path several large labels' voices shared one.

Whatever the engine, a name is decided per speaker or per group, never per sentence, with three outcomes: a clear match gets the name, a score in between is put to the user as "is this X?", and the rest stays an unnamed speaker (section 3.4). Registered voices are one file per person in a folder: the vectors of that person's samples, the embedding model that made them, and the recording and time range of each sample. Vectors of different models cannot be compared, so the model name is part of the file.

### 5.4 Presets from the detected hardware

The core reads the GPUs through Vulkan (vendor, memory) and proposes a preset. The user can change it.

| Detected | Transcription | LLM |
|---|---|---|
| GPU with 12 GB or more | Whisper large-v3 | 9–12B model |
| GPU with 8 GB | Whisper large-v3 (4.6–4.7 GiB at peak on Vulkan, 8× real time on the RX 7900 GRE) | 4B model |
| GPU with 4–6 GB | large-v3-turbo (2.1 GiB, 25–27×) or its q8_0 (1.3–1.5 GiB, 28×) | 4B model, or remote |
| No usable GPU, or only a small integrated one | turbo q8_0 on the CPU, with a warning about duration (3.8× on this 8-core desktop CPU, so about 16 minutes per hour of video) | remote, or none |

A small integrated GPU is not a GPU preset: the 2-unit Radeon here ran turbo q8_0 at 2.5×, slower than the CPU. Larger integrated GPUs are unmeasured, so the first run can time a few seconds of audio on each and keep the faster one. Speeds and memory in this table come from one AMD card and one CPU (section 3.6); turbo's accuracy against large-v3 is unknown until a hand-corrected transcript exists.

### 5.5 Data

One folder per video in the app's library:

- `project.json`: a random hex id, source path, size and modification time, duration, frame rate, whether the frame rate is variable, language.
- `audio.wav`: 16 kHz mono.
- `whisper.json`, `diarization.json`: the engine answers, each with its step record under `steps`, kept so everything derived can be computed again.
- `transcript.json`: the words and the sentences with their times, each with its speaker. `speakers` lists the speakers in letter order, with their seconds of speech alone; a word's fifth item and a sentence's sixth are an index into it, or `null`. `overlaps` lists the words that other speakers' turns overlap, with those speakers' indexes. Without speakers, both lists are empty and the items `null`.
- `<stem>.srt` and `<stem>.txt`, named after the video: the subtitles and the text (section 6.3).
- `settings.toml`, when the user writes one: this video's settings (below).
- `edits.json`: speaker names, chapters, cut decisions. The only file a user's work lives in.

Each step records what its output was made from: input, engine, model and parameters. The output file holds the record under `steps`, and `project.json` holds all of them; the audio step's is only there, since a WAV cannot hold it. A step is reused when the record it would write equals the stored one; `--redo` does every step again. The device is recorded and is never part of the key. Projects without records (M1) have their steps redone. Built on branch `m2` for three steps:
- Audio: the source's file name, size and modification time, ffmpeg's `-version` line and the extraction options. Not its folder: a project moved with its video keeps its audio. It is reused only while `audio.wav` still holds the samples it recorded. A video replaced by another file with the same name, size and modification time goes unnoticed: `--redo` is then needed.
- Transcription: the sha256 of the WAV's `data` chunk, not of the file, because ffmpeg writes its version into a `LIST` chunk; the file name, size and sha256 of whisper-server and of the whisper and ggml libraries beside it, which hold the model code; the names and sha256 of the Whisper and VAD models, and the Whisper model's DTW preset, from the manifest; the language asked (`auto` included) and the request's settings. With `--model auto` the key is checked before each model's attempts, with that model, and the GPU model's before any attempt: a result the CPU model made is reused by a run without a GPU (`--device cpu`, or no discrete GPU listed) or once the GPUs fail again, and redone once one works; a run without a GPU also keeps a result of the GPU model whose key matches but for the model, rather than replace it with the CPU model's, and says so; `--redo` there transcribes with the CPU model.
- Speakers (section 5.2): the same sha256 of the WAV's `data` chunk; the file name, size and sha256 of nemo-speech and of every shared library beside it (Windows) or in its `../lib` (Linux), not only ggml's, since its model code is also in its own and llama.cpp's libraries; the Nemotron model's name and sha256; the preset. `diarization.json` holds each label's turns as NeMo gave them, which may overlap another label's, and the same turns made exclusive, one speaker per instant: an overlapped instant goes to the turn already running (section 3.6). It also holds NeMo's output, with its input named `audio.wav` instead of its absolute path. `project.json`'s `diarization` block names the engine, the model, the attempt that ran and those that failed, the number of labels and whether it reached 8. The run's line counts the speakers with time of their own and tells apart a label NeMo found only while another speaks, which gets no words: `2 speakers, plus 1 found only while another speaks`. Such a label is still listed, with 0 s, and lettered after the others. When there are no speakers, the block holds the reason instead, and with `--no-speakers` it is `null`. The step runs after the transcription and before the transcript, the subtitles and the text, which take the speakers from it (below). A reused `diarization.json` has its two lists of turns made again from the NeMo output it holds, and is rewritten when they differ, so a file made under another overlap rule, or edited by hand, follows the current code. Its logs, in `logs/diarize/attemptN`, are kept and removed as the transcription's.
- A run that fails leaves `project.json` describing the result it found, with this run's source, probe and audio step, and leaves in place the engine logs `project.json` and `whisper.json` name (two results, after a run stopped between their writes): each result's own, and those of the attempts that failed during a request before it. A later run numbers its attempt folders around them, and removes them once `project.json` describes its own result. A log held open, by a viewer on Windows say, is left without failing the run, and removed by a later run that transcribes once it is closed.

Words to speakers (`speakers.py`, on every run). Words are placed in the groups the subtitles keep together, so that a change of speaker never starts a cue with punctuation; a group goes by its first word with a letter or digit. That word takes the speaker of the exclusive turn its middle falls in; else that of the nearest turn within 0.5 s; else that of the last word these two rules placed, when its group ended at most 2 s before (`join_gap_ms`; before the first such word, that word's when it starts at most 2 s after); else none. Letters go by speech alone, most first: `Speaker A`, `Speaker B`, until speakers are named. These values, the name, the subtitles' layout and the text's paragraphs are settings (below). When two or more speakers have words, sentences are also cut where the speaker changes. With one or none, they are cut at punctuation only, nobody is named, and the subtitles are those of Milestone 1 byte for byte. `project.json` gets `speakers` (label, letter, seconds, words) and `attach` (how many words each rule placed), and a warning when 2% or more of the words, and at least 20, have no speaker.

`project.json` records the sha256 of the subtitles and of the text the core wrote; before replacing one, it records the hashes the file may hold should the run stop there, each of which counts as the core's. Subtitles or text edited since are kept, with a warning, and written again only once deleted. When this run names speakers and its subtitles are none of those recorded for the kept ones (new words, names or settings), they go beside them, to `<stem>.speakers.srt`, with one warning, which also covers that copy when it cannot be written either. In any other run, the copy holds an earlier run's subtitles: it is removed, unless it was edited or cannot be removed (held open on Windows), and the warning on kept subtitles says so. The run's last line names the files that hold this run's subtitles and text: `<stem>.speakers.srt` when the subtitles went there, and `none written (<file> kept)` for a file kept without them. A project without that record (M1) has its subtitles written over; a text file or a `<stem>.speakers.srt` the core did not write is kept, with a warning when the run would have written over it. A file that already holds what the run would write is left untouched. The record goes by the file: on a disk that ignores case (NTFS, exFAT), a video typed in another case finds the records of the same files.

Settings (`settings.py`). The choices that shape the subtitles, the text and the speakers' names are in `settings.toml` files. The one shipped with the core holds the defaults, each with what it does, why it has its value (with the measurements behind it) and when a video may want another; the code reads its defaults from it. The data folder's file changes them for every video and a project folder's for its video, a later file winning, and each holds only the values it changes. There are ten: the speakers' name (`Speaker {letter}`), the 0.5 s reach and the 2 s join, the warning's share and fewest words; the subtitles' line width (42, from 33 to 80: below 33, generated word lists gave rare lines that start with a closing mark or end with an opening one; such a line can be built at any width, so the bound is a judgement), shortest and longest cue; the text's pause and longest paragraph. The engines' settings stay out: they are part of the step keys above, and some must stay as they are for the word times. A file is read whole before anything is written; a misspelt setting, a value of the wrong kind or out of range, or a name without `{letter}` once ends the run, naming the file and the setting. A file saved with a byte order mark or CRLF line ends reads as one without. A run reports each value that differs from its default, with its file, and `project.json` records the values used, in its last write only. A change needs no new transcription: the next run writes the subtitles and the text again (edited ones kept, as above). `local-transcribe settings [VIDEO]` writes the data folder's file, or the video's, with every setting commented out at its default, unless one is there, and lists the values in effect and where each comes from. The files are read with Python's `tomllib`, or `tomli` on Python 3.10.

All times are milliseconds; frames appear only at export.

The voice library is global: named speakers and their vectors. Voiceprints are biometric data: they stay on the machine, are never uploaded, and one action deletes a speaker and everything derived from the voice.

## 6. Chapters and cuts

### 6.1 Chapters

1. Build numbered paragraphs from the transcript (speaker, start time, text).
2. Ask the LLM for chapter starts as **paragraph numbers** with a title, in the video's language, under a JSON schema that only accepts numbers in range. Give it a target count from the duration. Ask for an importance level per boundary.
3. In code: map each number to the time of its first word, move it back to the preceding silence, then enforce YouTube's rules (first at `00:00`, at least three, ascending, at least 10 s each).
4. A "fewer / more chapters" control filters by importance without calling the LLM again.
5. A two-hour transcript is about 25–40k tokens: one pass where the model's context allows it, otherwise overlapping windows and a merge pass.

Research reports that zero-shot LLMs produce about twice too many chapters and degrade beyond 20–30 minutes. The target count and the importance filter are there for that. Quality is measured on the 397 transcribed videos that already have chapters (to check first: how many are creator-written and not YouTube's automatic ones).

### 6.2 Cuts

Two sources of proposals, never applied automatically:

- **Detectors (no LLM, instant, explainable).** Dead air from the gaps between word times and the audio level. Repeated takes: consecutive sentences that start alike, keep the last. Filler words from a French and an English list (limit: Whisper often omits fillers, so this finds only those it wrote). Per-speaker selection.
- **LLM proposals.** Off-topic or redundant passages as paragraph ranges with a reason. Same rule: paragraph numbers, never timestamps.

Review: the transcript is the editor. A proposed cut is struck-through text with its reason; the user accepts or rejects per item or per category, sets the padding around cuts, and plays the video with cuts applied.

### 6.3 Exports

| Export | For |
|---|---|
| YouTube chapter text | Pasting in the description. Computed on the timeline after cuts. |
| SRT, VTT, plain text | Subtitles and transcript, with speaker names |
| FCP7 XML | Premiere, Resolve |
| FCPXML | Final Cut, Resolve |
| OTIO, with chapter markers | Kdenlive, Resolve, recent Premiere |
| LosslessCut project (`.llc`) | Users without an editor. Cuts land on keyframes: fine for dead air, not for filler words. |

Built in M2, on the command line: the SRT starts the first cue of each speaker's run with `Speaker A: `, counted in the line's 42 characters. `<stem>.txt` holds paragraphs of whole sentences, each under a `[hh:mm:ss]` header that gives the speaker's name where their run starts; a new paragraph starts at a change of speaker, after a pause of 2 s or more, or once a paragraph has lasted 60 s. These are the defaults of the settings files (section 5.5). With fewer than two speakers, neither file names anyone. The cuts at speaker changes make more short cues: on the 12-minute sample, cues under 1 s go from 4 to 16, 6 of them with a name. The shortest with a name lasts 0.26 s; the shortest of all, 0.22 s, is there without speakers too. Cue timing is unchanged for them (section 9, M2, open).

Variable frame rate (OBS and phone recordings): detect at import with ffprobe, warn, and offer a constant-frame-rate copy before any editor export.

auto-editor (Unlicense) already writes these timeline formats and reads its own JSON timeline. Milestone 5 first checks whether shipping it as the exporter replaces writing them.

## 7. Packaging and distribution

- **Installer**: shell, core, ffmpeg, `whisper-server` (the portable Vulkan build as CI packs it, only what the server loads: 28 files and 64 MB on Linux, 20 MB as tar.gz; 22 files and 57 MB on Windows, 17.7 MB zipped), the diarization engine (speakrs: 21 MB compressed; or NeMo-Speech.cpp: 19 MB compressed), `llama-server`; the size is to recount from these (about 100–150 MB was the estimate before Milestone 0). Windows: NSIS installer. Linux: AppImage and `.deb`.
- **First run:** hardware check, preset proposal, model download with progress. Whisper large-v3 is 3.1 GB. The LLM is downloaded the first time the user asks for chapters or cuts.
- **Models:** Whisper ggml files are public on Hugging Face (the sniff_machine Dockerfile already downloads them without a token). Diarization weights from their own ungated repositories (speakrs's CC-BY-4.0 conversions, or Nemotron under OpenMDW 1.1, whose text the core ships beside its manifest) and WeSpeaker's ResNet34-LM in ONNX (26.5 MB, CC-BY-4.0), with the attributions in the About page; community-1 from a mirror only for the optional PyTorch pack. No Hugging Face account for the user.
- **Engine builds:** `whisper-server` with Vulkan is built in CI for Windows x64 and Linux x64 from a pinned commit, with `GGML_NATIVE=OFF`. Upstream publishes none. The Linux build (Ubuntu 22.04 runner) needs glibc 2.34 or newer, `libgomp` and a GCC 12 C++ runtime (`GLIBCXX_3.4.30`). Ship `libgomp` beside it, but not `libstdc++`. The Vulkan driver runs inside the server's process and links the system's `libstdc++` (Mesa's RADV and lavapipe do here). A bundled copy older than the system's would load first and leave the driver without the symbols it needs. The C++ runtime is therefore a requirement. By their GCC versions it should exclude the RHEL 9 family and keep Ubuntu 22.04, Debian 12 and later, but no distribution was checked. The CI tarball does not ship `libgomp` yet. The CI recipe pins master 140136e, timed on the 12-minute sample: 88.9 s per request against 92.1 s for v1.9.5 + a46fadb (section 3.6), with identical words. Since run 48129257156, the Windows zip carries the VC++ and OpenMP runtime DLLs (the earlier zip of run 48085442954 lacks them). Whether they are enough on a Windows without the VC++ runtime installed is not tested: the CI runner has it. The DLLs come from the CI runner's Visual Studio, and Microsoft limits redistributing them to licensed Visual Studio users. The owner holds no such licence yet, so these zips serve the owner's own tests only (decision 8). speakrs and NeMo-Speech.cpp ship as their prebuilt releases. NeMo-Speech.cpp's Windows zip also carries Microsoft's runtime DLLs beside the exe (`msvcp140*`, `vcruntime140*`, `vcomp140`, `concrt140`), so decision 8 applies to it as to the `whisper-server` zip: the owner's own tests only, until a licence or Microsoft's redistributable covers them.
- **Signing:** sign the installer and every sidecar. An unsigned engine is what antivirus removes. The code stays closed at first (section 10), so SignPath Foundation and Certum Open Source, both for open-source projects only, wait until it opens. Until then (section 3.5): alpha testers can run unsigned builds, with a SmartScreen "Run anyway" and a possible Smart App Control block; a public release needs either a certificate issued to an individual (Certum from €209, SSL.com from $129 a year plus a signing plan), whose SmartScreen prompt fades as reputation builds, or the Microsoft Store as an MSIX package, which the Store signs for free. Whether the Store accepts the sidecars and the models downloaded after install is not verified. Each release signs many files (app, installer, ffmpeg, Python, and each engine's executables and libraries: about 14 for the Windows `whisper-server` build alone, by its recipe; not built yet): count signatures when choosing a plan. Azure Artifact Signing is closed to individuals outside the USA and Canada.
- **Licences while closed:** every component planned allows it, with conditions (section 3.5). ffmpeg ships as an LGPL build, as a separate executable, with its licence and its exact source hosted next to the download. CC-BY-4.0 model files get credit, a licence link and a "modified" notice, and the app's terms place no restriction on them. The manifest carries each model's licence and attribution text, and an About page lists every third-party licence, including what the Python wheels bundle.
- **Diagnostics page:** GPU found, Vulkan loader found, a 10-second self-test per engine, and the exact reason when something fails. If an engine file is missing, offer to download it again.

## 8. Repository layout

```
core/            Python package: pipeline/, engines/, domain/, exports/, store/, api/
ui/              web front-end
shell/           Tauri app
engines/         build recipes and pinned versions of the sidecars
models/          manifest of models (URL, sha256, size, licence, attribution, min GPU memory)
eval/            evaluation sets and scripts (transcription, diarization, voices, chapters)
spikes/          dated probes, starting with 2026-12-08_backend_probe/
tests/
```

The repository will be published later (section 10), so from the first commit it holds no home paths, no recording ids or titles, no audio, no voice vectors and no evaluation data. Machine paths and the lists of recordings come from the ignored `local/` folder, and recordings are named by neutral keys (R01–R30, T01–T20). The spikes of 2026-12-08 were scanned for private data on that day and cleaned; they are scanned again before the code opens, since names spoken in a video, or a topic, can identify a recording without any id. Commits carry the owner's usual git identity (the owner's choice, 2026-12-08). The repository is private on GitHub until the code opens.

## 9. Milestones

Each milestone after M0 ends in something a person can run.

**M0. Spike: settle the engines.** No product code.
- Build `whisper-server` with Vulkan for Windows and Linux, on an old enough Linux base (glibc) and with `GGML_NATIVE=OFF`. The Linux build runs here; the Windows build needs a hosted CI runner, so its recipe is written now and run once a private repository exists. Run the 12-minute sample on this machine's host drivers: both AMD Vulkan drivers installed here (Mesa's RADV 23.2.1 and AMD's packaged driver, vulkan-amdgpu-pro 24.10) and the integrated GPU as a stand-in for small hardware. Windows+AMD can be run on this machine if its Windows partition boots (to confirm). The NVIDIA cells wait for a card (decision 3): a rented cloud GPU or a tester. Pass: it completes, every word has a DTW time, at least 5× real time, and at most 15% of the HIP reference's words left unmatched after lower-casing and removing punctuation (the threshold is a proposal; measured 6.5–9.1%, section 3.6). The 8 GB card stays unmeasured until one is available.
- If it fails on Windows+AMD, the likeliest place given the open crash reports, try in this order: the Vulkan patches Vibe carries for ggml; a whisper.cpp master build after 2026-12-07, which carries the fixes for older AMD GPUs (section 3.5); another ggml runtime that publishes Windows Vulkan builds (NeMo-Speech.cpp with Nemotron 3.5 ASR, which transcribed French on an AMD GPU in one report) behind the same contract; transcription on CPU for that cell.
- Diarization: run candidates A and B, and C on CPU, on 30 of the 417 stored diarizations. Record speed, speaker count, and agreement with the stored result ([score.py](spikes/2026-12-08_m0_diarization/score.py), whose frame measure is that of [compare_diar.py](spikes/2026-12-08_backend_probe/compare_diar.py)). The noise floor is 98.66%: pyannote on CPU against itself on GPU. Proposed pass for a default: no PyTorch, at least 10× real time on CPU or through Vulkan, the same speaker count on 8 files in 10, a median agreement of 90% or more, and the worst five listened to.
- Candidate D on the same 30 recordings: SaT sentences without diarization, an ONNX speaker-embedding model on CPU, and a clustering better than a fixed cut (tuned on stored diarizations outside the 30). Split sentences longer than about 10 s before embedding. Keep only detected speech in each sentence's audio and leave sentences with too little speech out of the grouping; include recordings with background music (R20 is the known hard case). Score every candidate per word as well as per frame: D's sentence spans include pauses, so the frame score understates it (section 3.4), and the per-word score is what the transcript shows.
- Voices: the 417 stored results already hold pyannote's vector per speaker, and the database holds the ECAPA embedding of every turn. Adapt `speakers/evaluate_speakers.py` (leave one content out) to score both. The labelled set is small, 8 named speakers and 12 labels carrying a name: enough to see a clear difference, not to set a threshold. Decides whether `/embed` exists.
- Smaller hardware: time large-v3-turbo on Vulkan and a CPU-only run.
- English: the stored data has none. Collect a few English videos with speakers to name, and hand-correct a reference transcript for one French and one English sample.
- Closed distribution: compare the interim signing routes for an individual, and check the licence of every bundled binary and model.
- Output: one results table, and the engine choices of section 5 confirmed or changed.

Status on 2026-12-08 (results in section 3.6):
- **Done.**
  - The Linux build and its runs. They pass on the discrete GPU under both drivers once the driver and the device are set, with the cooperative-matrix shaders off on AMD's Linux driver: 8.0–8.6× with large-v3, a DTW time on every word, 6.5–9.1% of words unmatched. They fail with nothing set (crash). The integrated GPU and the CPU stay under 5×.
  - Diarization A, B and D on the 30 recordings, timed: none passes every criterion.
  - The listening of the 16 recordings, and of the 14 stretches where NeMo said the main speaker against pyannote (section 3.6). The other direction followed at the start of M2, on 2026-12-09.
  - Voices: no measurable difference between pyannote's vectors and ECAPA's (4 same-person comparisons, one person), so `/embed` is dropped. WeSpeaker's ONNX model gives a vector per speaker from speakrs's or Nemotron's turns (section 5.2).
  - speakrs probes on tuning recordings: its thread settings, and running beside Whisper.
  - Smaller hardware: turbo, its q8_0, the integrated GPU and the CPU.
  - The Windows + AMD run, by hand on this machine's Windows partition ([WINDOWS_TEST.md](spikes/2026-12-08_m0_whisper/WINDOWS_TEST.md)): it passes, at 10.0 to 10.5× with large-v3 and AMD's driver as it is, and NeMo finds the same speakers as on Linux (section 3.6). The Windows and Linux builds of whisper.cpp 140136e succeeded in this repository's GitHub Actions at the first attempt ([whisper-vulkan.yml](.github/workflows/whisper-vulkan.yml)), and again from branch `m1` in run 48129257156, with the runtime DLLs in the Windows zip and only what the server loads in both packages.
  - Closed distribution: researched (section 3.5).
- **Not done.**
  - The NVIDIA cells.
  - C on the CPU over the 30 recordings: it is the reference itself, and its CPU speed is in section 3.1.
  - English, and the hand-corrected transcripts.
  - Recognising people across videos with the vectors computed from the engines' turns (section 5.2).

**M1. Pipeline from the command line.** `video in → project folder + SRT out` on Linux and Windows: ffmpeg, the engine supervisor with its choice of GPU driver and device, AMD's workaround where its driver needs it, the log check and the fallback to the CPU (section 5.1), the Whisper sidecar, the model manager, the ported word and sentence code. Testers drop a video on an executable.

Status on 2026-12-08: the first slice is in [core/](core/) (branch `m1`), run on Linux and Windows.
- **What it does.** `local-transcribe transcribe VIDEO`, or a video given alone (as dropping it on an executable does):
  - extracts the audio;
  - downloads and verifies the models: resumed after a cut, checked by sha256, one process at a time;
  - starts `whisper-server` through the supervisor and picks French or English;
  - writes the project folder `<file name>.transcript` next to the video, or in the app's data folder when that folder is read-only. It holds the audio, the raw result, the words, the sentences and the SRT. `project.json` records the device used, what failed on the way, and any language warning.
- **When a GPU fails.** A GPU that fails at start, during detection or during transcription gives way to the next attempt, then to the CPU. A GPU on AMD's driver that reports matrix cores is tried on Windows with ggml's cooperative-matrix shaders on, then off, and elsewhere with them off only (section 5.1).
- **Tests.** 204 tests: 197 without an engine and 7 with one. All pass on Linux with the CI build 140136e. On Windows, at commit 8fb608f (2026-12-08): 139 passed and 50 skipped without an engine, as predicted (the skipped ones start POSIX stand-ins), and 6 of 7 with it. The seventh expected AMD's driver to abort with the shaders on, which the Windows driver does not do; it was rewritten to transcribe with whichever attempt the warm-up accepts. At commit 4486d7e (2026-12-09): 140 passed and 56 skipped, as predicted, and 7 of 7 with the engine; the AMD test kept the attempt with the shaders on.
- **Windows.** Run by hand on this machine's Windows partition on 2026-12-08, at commit 8fb608f ([WINDOWS_TEST.md](spikes/2026-12-08_m0_whisper/WINDOWS_TEST.md), section 7):
  - The sample: 89 s in all, of which transcription took 80.2 s (9.2×), with the shaders off as the core then set them. 1965 words: the same words and sentences as the core makes on Linux from the same raw result. `project.json` as expected, with no failure and no warning.
  - Models folders with accented names (ANSI code page 1252), and a dead proxy: pass.
  - Ctrl+C printed `cancelled` and exit code 130, and a server named without `.exe` listed the same devices (both seen by the owner, not saved). No error dialog was seen.
  - Closing the window and killing the core's Python process left server logs that stop mid-run on a complete line, with nothing after: consistent with the server ending with the core. Whether a `whisper-server.exe` was left was not saved.
  - A missing DLL gave an error, but its exit code was not saved (the core returns 1; the owner recalls another number).
  - Second session, 2026-12-09, at commit 4486d7e, with the shaders on by default: the sample took 75.9 s in all, of which transcription 68.5 s (10.7×), with no failure and no warning, and the same words and word times as the server started by hand. `transcribing: N%` climbed. The checks now saved to files: no `whisper-server.exe` left after closing the window, after killing the core's Python process, or after Ctrl+C (exit code 130); a missing DLL gave the `0xC0000135` error and exit code 1 within a second, with no dialog; a server named without `.exe` listed the same devices. Accented models folders and a dead proxy passed again.
  - Not run on Windows: the fallback from the shaders on to off (nothing failed).
- **Word times.** A review found that the formula ported from sniff_machine moves the first words after a pause that VAD removed too early, by up to the pause's length. The same formula is in sniff_machine ([NOTE_vad_word_times.md](spikes/2026-12-08_m0_whisper/NOTE_vad_word_times.md)). The new mapping uses the speech region in which each word's DTW time falls.
  - On the 12-minute sample, checked against whisper.cpp's own map read from the server's log, word starts more than 0.5 s off fall from 39 to 6 of 1957, and those more than 2 s off from 11 to 0 (the largest error from 10.6 s to 1.7 s).
  - The words are the same as Milestone 0's (1957). Their times now differ from Milestone 0's and sniff_machine's around VAD joins.
  - An exact mapping needs the VAD table, which the server writes to its log but not to its response.
- **Speed.** The command line's transcription took 90 s on the sample (8.2×) with the CI build on Linux, and on Windows 68.5 s (10.7×) with the shaders on, 80.2 s (9.2×) with them off.
- **Not done.** The executable, the engine download, SaT sentences.
- **Open in M1.**
  - On Windows, a GPU that fails with the shaders on after the warm-up starts the transcription again with them off, from the beginning. The warm-up runs the encoder and the decoder on silence, and ggml compiles some pipelines only when a real request first needs them.
  - On Linux the attempt with the shaders on runs only in the engine test: if AMD fixes its Linux driver, the core keeps the slower setting until `supervisor.TRY_COOPMAT_ON` changes. That test aborts the engine on purpose there, which writes a core dump of about 0.7 GB where core dumps are enabled (Ubuntu's default limit of 0 writes none).
  - What `project.json` does not record: whether Windows put the server in the core's job (only printed), the time of each step (only transcription and total), and the log of an attempt that failed at start. A failure during a run records its log's absolute path.
  - Reusing the finished steps of a project run again (section 5.5): done on branch `m2` for the audio and the transcription. A second run of the same video starts no server: 0.4 s for 60 min of audio, with the stand-in server and this machine's ffmpeg. On Linux, 295 tests without an engine pass.
  - Choosing the model from the GPU's memory (section 5.4). Today large-v3 goes to every discrete GPU, and a card that runs out of memory gives way to the next device.
  - Downloading the GPU model only once a GPU has worked.
  - Removing the `audio.<pid>.part.wav` a hard kill leaves behind.
  - Adding the file time to the `.verified` stamp.
  - Detecting a variable frame rate in MKV, which M5 needs.
  - Two read-only sources with the same file name, which share one folder name in the data folder (the second needs `-o`).
  - Whether a Windows machine without a Vulkan driver can start this `whisper-server` at all, even on the CPU (unverified).
  - Unit-test gaps a mutation run found: the guard on the last token's DTW time, a closing quote after a sentence's end, a sentence starting at its earliest word, the frame-rate check, and cover art counted as video.

**M2. Speakers.** The listening of NeMo's other direction came first (done, section 3.6). Then NeMo's Nemotron behind `/diarize` (section 5.2), one vector per speaker computed by the core with WeSpeaker's ResNet34-LM in ONNX and checked first for recognition across videos on the named speakers, turns merged into the transcript, the voice library: name a speaker, recognise them in the next video. Still command line, with SRT and text carrying names.

Status on 2026-12-10, on branch `m2` (not yet run on Windows):
- **Done.**
  - The listening of the other direction, and of whose words overlapped speech holds (section 3.6).
  - The speakers step. `transcribe` runs nemo-speech after Whisper and writes `diarization.json` (sections 5.2 and 5.5). It takes `--speakers`/`--no-speakers` and `--nemo-speech`, and `devices` says where speakers are found for each `gpu:N`.
  - A two-voice test file built from public-domain recordings ([core/tests/fixtures/](core/tests/fixtures/)).
  - Words attached to speakers in `transcript.json`, the subtitles and a new text export (sections 5.5 and 6.3). On the 12-minute sample, on Linux: 3 speakers; 16 of 1957 words without a speaker (0.8%); 134 sentences and 221 cues, against 107 and 201 without speakers.
  - The 2 s join, measured with NeMo's turns on Milestone 0's 30 recordings: it leaves under 2% of each recording's words without a speaker (median 0.1%). It is there for that, not for accuracy: of the joined words that pyannote's stored result gives a speaker, about half get the same one, at any distance up to 5 s, and most joined words have no speaker in pyannote's result at all.
  - The owner's answers of 2026-12-10: the 2 s join and the warning from 2% of the words are kept. An unedited `<stem>.speakers.srt` is removed by any run whose subtitles do not go to it (a later run naming no one, or a setting changed and then changed back, left it out of date). The last line names the files that hold the run's output. One warning covers kept subtitles and a copy that cannot be written either. The speaker count tells apart a label with no time of its own. A run whose speakers step fails or is not installed removes the copy too, as it writes unedited subtitles and text again without names; the next run with speakers writes the copy again (section 5.5).
  - The settings files and `local-transcribe settings` (section 5.5): ten settings, their defaults and explanations in the shipped `settings.toml`. With no settings file, the 12-minute sample gives the same subtitles, text and `transcript.json`, byte for byte, as before them.
- **Tests.** 896 without an engine and 11 with one (Whisper's 7, NeMo's 4), all passing on Linux with the CI build 140136e and nemo-speech 0.3.1. On Windows, 661 passed, 234 skipped and 11 deselected are predicted from the collection ([WINDOWS_TEST.md](spikes/2026-12-08_m0_whisper/WINDOWS_TEST.md), section 7). Its section 8 checks the speakers' paths, processes, a missing DLL and the devices there, the subtitles and text with names, and the settings files.
- **Open, for the owner.** One-word speaker runs at the edge of a turn are left as they are until those places are heard, though they make short cues with a name (section 6.3). For the settings: the narrowest line allowed (33); a speaker's name may end with spaces or hold invisible format characters.
- **Not done.** The vectors; the voice library and naming; the Windows run.

**M3. Desktop app, first alpha.** Installer, first-run wizard, import with progress, transcript view synchronised with the player, rename speakers, export SRT, VTT and text. The player decision is tested here: a low-resolution preview copy made by ffmpeg so that playback does not depend on the webview's codecs. If Linux playback stays unreliable in Tauri's webview, switch the shell to Electron; the core and UI do not change.

**M4. Chapters.** The LLM sidecar and its model download, chapter proposals, the chapter editor, YouTube export, and the evaluation on the chaptered videos.

**M5. Cuts.** Detectors, LLM proposals, the review editor with preview, editor exports, variable-frame-rate handling.

**M6. Release.** Signing, updater, diagnostics and self-repair, French and English UI, user guide.

## 10. Decisions (2026-12-08 and 2026-12-09)

| # | Question | Decision | What it changes |
|---|---|---|---|
| 1 | Own app, or build on Vibe? | Own app | Vibe stays the reference for packaging (Tauri sidecars, ggml Vulkan builds). |
| 2 | Open source? | Yes, but later | SignPath Foundation is out until the code opens: interim signing was compared in M0 (sections 3.5 and 7). Every bundled component must allow closed distribution. Nothing private enters the repository history (section 8). The licence is chosen when the code opens. |
| 3 | Test hardware | This machine's Windows partition works, for Windows + AMD. For NVIDIA, the owner can reach cards of 8 GB and more; a Windows machine with an old 2 GB NVIDIA card also exists but is not representative (8 GB is about the typical card today). | Windows+AMD is tested on this machine's Windows partition, and NVIDIA on a card of 8 GB or more. The 2 GB card is at most an optional smoke test; the plan does not shape itself around it. Nemotron diarization takes about 0.13 GB of GPU memory at any length (its RAM grows with the length: 0.9 GiB for 46 minutes, 7.8 GiB for 7 hours). Windows + AMD ran on 2026-12-08 (section 3.6), with this repository's CI build of `whisper-server` and NeMo-Speech.cpp's prebuilt binaries. |
| 4 | Languages | French and English for now, if any language costs more work | It does cost more, mostly outside the engines. Whisper and SaT are multilingual, and the pipeline will assume no language. What each extra language costs: a filler-word list, prompts checked for chapter and cut quality, an evaluation set, and the UI translation. None of that exists for English yet either: the stored data is all French. So French and English are what gets built and tested; another language means those four items. |
| 5 | Core in Python or Rust? | Python | As planned: an embedded CPython without PyTorch, and the sniff_machine pure functions ported. |
| 6 | Default diarization engine: speakrs (A) or NeMo's Nemotron (B)? | B, NeMo's Nemotron; speakrs stays as an option on the CPU | Decided by the rule set before the last listening: B if most disputed stretches were the main speaker. All 14 were (section 3.6). A's lead in agreement with pyannote was mostly pyannote agreeing with itself; the extra speakers A finds are mostly the main person split off. B passes the speed criterion (502× on the GPU, 42× on CPU), is prebuilt for Windows and takes 0.13 GB of GPU memory. Still to check by ear: B giving a guest's speech to the main speaker (M0 status, section 9). |
| 7 | What "voice identification" means | The YouTuber registers their own voice, and those of other YouTubers in the video, as references; the transcript names each speaker after the registered voice it matches | Section 2. What the diarization engine must get right is the naming of registered people: merging another person into a registered one gives that person's words the wrong name, while splitting a registered person is undone when each part matches the reference (section 3.6). |
| 8 | The VC++ and OpenMP runtime DLLs in the Windows zip (2026-12-08) | The owner holds no Visual Studio licence yet, and the project stays private for a while | The CI zip bundles the DLLs for the owner's own tests. Before a build goes to anyone else, either a licence covers redistributing them, or the installer runs Microsoft's VC++ redistributable and the zip drops them. |
| 9 | ggml's cooperative-matrix shaders on Windows with AMD's driver (2026-12-09) | Tried on first, then off if that attempt fails; off only on Linux, where they abort | Large-v3 runs 9 to 14% faster with them on and passes the criteria; which setting is more accurate is not known without a hand-corrected transcript (section 3.6). The core ran with them on under Windows on 2026-12-09: 68.5 s on the sample, the same words as the server started by hand. |

For decision 6, the reason the sentence route was first considered, pyannote's Hugging Face token, is met by both A and B: their weights download without a token and they run offline. Naming per speaker with three outcomes (section 5.3) works the same with either.

## 11. Not verified

- Anything on NVIDIA, and an 8 GB card (none available, section 10). The Vulkan results rest on one AMD card and the CPU's integrated GPU on Linux, and on that card alone on Windows.
- Windows rests on one driver version (32.0.32029.2010) and one or two runs per setting in each of two sessions: its GPU memory and its integrated GPU are unmeasured. The core has not met a crash after the warm-up there, so the fallback from the shaders on to off has run only on Linux, in tests.
- English, from transcription to chapters: the stored data is all French.
- Speed and memory of any LLM on Vulkan.
- Why Vulkan is slower here than in section 3.1's container: the older Mesa, the portable build, or the matrix cores today's runs did without. And whether a newer AMD Linux driver, or a build with an older shader compiler, avoids the crash with nothing set (AMD's Windows driver, which reports `KHR_coopmat_m1` where the Linux one reports `KHR_coopmat`, does not crash).
- Nemotron giving a guest's speech to the main speaker: heard only where the engines disagree (section 3.6); 198 words lie in pieces too short for the voice check. And both engines on overlapping speech: the scores use pyannote's exclusive turns, which keep one speaker per instant. The core's rule for an overlapped instant, the turn already running, rests on 28 heard overlaps. Few of them are a short turn inside a longer one where pyannote sides with the latest start. Where an overlap holds both people's words, the newer person's first words go to the running speaker (section 3.6).
- NeMo-Speech.cpp through the core on Windows: the paths it reads in the ANSI code page, the job object, a missing DLL, its device lines and the shaders on (WINDOWS_TEST.md, section 8). The probes of section 3.6 ran on Linux only.
- speakrs's speed on other CPUs, and how much of Whisper's 12% difference between two sessions comes from the GPU's state. The side-by-side run of speakrs and Whisper was done once, on one recording.
- The scores against people, and the guest tests, rest on pyannote's turns with a person per label, which favours speakrs (section 3.6); whether the unknown labels of R20, R24 and R26 are distinct people; naming a registered guest is measured on 7 guests.
- Recognising people by voice beyond the 8 named speakers. Vectors from speakrs's or Nemotron's turns match pyannote's on 5 tuning recordings; recognition across videos with them is not tested.
- Integrated GPUs larger than this 2-unit Radeon.
- That a mirror of community-1 (only for the optional pack C) is acceptable to its authors: the licence text allows it, nobody confirmed it.
- Video playback in Tauri's Linux webview.
- Whether auto-editor can serve as the exporter.
- Which formats Premiere and Resolve import today: Adobe's pages could not be read, and Resolve's list comes from a copy of the version 18 manual. Test each export in the real editor in M5.
- `chat_json()` against `llama-server` (the `chat_template_kwargs` field).
- Transcription accuracy itself, and so whether turbo is worse than large-v3. Two backends running large-v3 differ by 4.5–9.1% of words on this sample (word error rate 7.4–11.4%), and turbo differs from large-v3 on the same backend by 7.4–9.9% (11.5–14.2%, HIP's q8_0 aside): neither says which is right. Accuracy needs a hand-corrected reference, not a comparison between backends.

## 12. Sources

- ROCm release notes and compatibility matrix: https://rocm.docs.amd.com/en/latest/about/release-notes.html, https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html
- Docker Desktop GPU support: https://docs.docker.com/desktop/features/gpu/
- ONNX Runtime releases: https://github.com/microsoft/onnxruntime/releases
- whisper.cpp releases and issues: https://github.com/ggml-org/whisper.cpp/releases, https://github.com/ggml-org/whisper.cpp/issues/4046, https://github.com/ggml-org/whisper.cpp/issues/3662
- pyannote community-1: https://huggingface.co/pyannote/speaker-diarization-community-1, https://github.com/pyannote/pyannote-audio/issues/1905
- speakrs: https://github.com/avencera/speakrs
- NeMo-Speech.cpp: https://github.com/NVIDIA/NeMo-Speech.cpp
- Diarization CPU benchmark: https://memozero.io/en/blog/speaker-diarization-models-comparison/
- Vibe: https://github.com/thewh1teagle/vibe
- llama.cpp: https://github.com/ggml-org/llama.cpp/releases
- YouTube chapters: https://support.google.com/youtube/answer/9884579
- auto-editor: https://github.com/WyattBlue/auto-editor
- LosslessCut: https://github.com/mifi/lossless-cut
- Chapter-Llama: https://arxiv.org/abs/2504.00072
- Windows signing: https://learn.microsoft.com/azure/artifact-signing/quickstart, https://signpath.org/terms, https://learn.microsoft.com/en-us/windows/apps/package-and-deploy/smartscreen-reputation, https://shop.certum.eu/standard-code-signing-in-the-cloud.html, https://learn.microsoft.com/en-us/windows/apps/publish/store-policies
- Milestone 0 research (section 3.5): the links in its table; the full claim list with quotes is kept outside the repository
- Tauri sidecars: https://v2.tauri.app/develop/sidecar
