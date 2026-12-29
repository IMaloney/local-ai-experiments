# Would I let TinyASR caption a Short?

I expected it to struggle with “MLX.” but it didn't. It got all five right. There were a few hiccups, though. At 52.92 seconds, it heard “bites” instead of “bytes.”

This is one speaker and one 73.437-second recording. The five mentions are a spot check. There are other mistakes in the [raw transcript](example/transcript.txt), including “for my last video” where I said “from my last video.”

## Try the same audio

The input is a mono, 16 kHz, 16-bit PCM copy of my edited narration for [Short 2](https://www.youtube.com/shorts/7u_BVnQ6-ew). I used the audio master before YouTube compression. The recognizer gets no script or vocabulary hints.

From this directory, with a recent version of Node.js and curl installed, run

```sh
node transcribe.mjs --prepare
node transcribe.mjs short-02.wav my-run
diff -u example/transcript.txt my-run/transcript.txt
```

The first command downloads missing files from [this TinyASR revision](https://github.com/dkaraush/tinyasr/tree/8bdecc4d2bdd3eb53f3c7961372f8b102ea86dd0). Expect 33,400,935 bytes compressed for the English speech pack. The voice activity detector and WebAssembly runtime are separate downloads at about 1.94 MB and 0.89 MB respectively. File sizes tell you how much to download, not how much RAM to budget :)

After preparation, transcription runs offline. I tested this on Apple silicon with Node 26.13.1.

If the transcript matches, diff prints nothing. Use a new folder name on each run. For your own recording, substitute another 16 kHz mono signed 16-bit PCM WAV.

## Check the result

- [words.json](example/words.json) contains the raw words and estimated timestamps in seconds. Search for “MLX” and “bites.”
- [transcript.txt](example/transcript.txt) joins those words with spaces.
- [captions.srt](example/captions.srt) and [cues.json](example/cues.json) are display formats my script creates. It groups words into short lines and adjusts how long they stay visible. The replay uses its own line breaks and highlights.
- [run.json](example/run.json) records the input hash, model revision, language, runtime and platform.

The transcript is intentionally uncorrected. The source audio, spoken context and on-screen correction in the video are how to check the spelling.
