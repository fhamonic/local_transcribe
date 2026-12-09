# Test fixtures

- `jfk.mp3`: 11 s of John F. Kennedy's inaugural address (1961), a public-domain recording, as distributed in
  whisper.cpp's `samples/` folder (MIT licence). English; the tests check its well-known sentence.
- `two_voices.mp3`: 37 s, mono, 16 kHz, 32 kb/s, built by `make_fixtures.py` (sha256
  `915a00dfa55f4635e97e65f012fa3775784c309f32a7981c2eacb080c7403dc3` with ffmpeg 4.4.2). Voice A is `jfk.mp3`, cut
  at 4.85 s. Voice B is 25.9 s of whisper.cpp's `gb1` sample, raised by 7 dB and put in the cut. The voice changes at
  4.85 s and 30.75 s. Both cuts fall inside pauses.
  - `gb1` is the file whisper.cpp's `make samples` saves as `samples/gb1.ogg`: Wikimedia Commons page id 9027672
    (`https://commons.wikimedia.org/w/index.php?curid=9027672`), 1,667,662 bytes, sha256
    `97a6384767e2fc3fb27c7593831aa19115d909fcdb85a1e389359ecc4b92a1e8`. Commons marks it "Public domain", as a
    US-government radio address.
  - The speaker diarization tests expect two speakers, changing near those two points.

No fixture holds audio, text or times from the owner's recordings.
