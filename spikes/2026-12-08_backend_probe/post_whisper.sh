#!/bin/bash
# usage: post_whisper.sh <host:port> <wav> <out.json> [language]   (same request as sniff_machine's wav_to_whisper_result)
set -u
start=$(date +%s.%N)
code=$(curl -sS -o "$3" -w '%{http_code}' "http://$1/inference" \
  -F "file=@$2" \
  --form-string "language=${4:-fr}" --form-string "response_format=verbose_json" \
  --form-string "beam_size=5" --form-string "temperature=0.0" --form-string "temperature_inc=0.4" \
  --form-string "entropy_thold=2.20" --form-string "logprob_thold=-0.8" --form-string "no_speech_thold=0.4" \
  --form-string "max_context=0" --form-string "suppress_nst=true" --form-string "split_on_word=true" \
  --form-string "vad=true" --form-string "vad_threshold=0.6" --form-string "vad_min_silence_duration_ms=500" \
  --form-string "vad_max_speech_duration_s=20" --form-string "vad_speech_pad_ms=400" --form-string "max_len=1")
end=$(date +%s.%N)
echo "http=$code seconds=$(echo "$end - $start" | bc -l | xargs printf '%.1f') bytes=$(stat -c %s "$3")"
