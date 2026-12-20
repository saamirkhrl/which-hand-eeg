# BEATS: shot spec (source of truth for V1 composition and V2 audio)

## Ground rules
- 1920x1080, 60 fps, pure `seek(t)` (product-launch-motion skill). Duration = `vo_end + 2.4` s, must land in 45-60 s.
- All event times are `anchor + offset`. Anchors live in `video/timing.json` (word start times in the voice take, seconds from video start). Provisional values are below; the manager replaces them with the measured ones after the voice is recorded. Never hard-code a time that should follow the voice.
- Background: flat near-black `#0A0C10`, faint vignette. One accent: mint `#5EF2C2` (model, correct, the 76.6). Text `#F2F4F7`, muted `#8A93A0`. Warm red `#FF5A4E` ONLY inside the twist (S4-S5: the 79.8 bar edge, eye region, "miss"). No glows, no particles, no gradients on UI chrome.
- One font: Inter (OFL), bundled in `video/assets/fonts/`, tabular numbers for counters. Minimum text size 30 px; captions 64-110 px; hero numbers 220-320 px.
- Camera never stops: every shot has a slow drift (8-20 px/s), a slight 3D tilt (rotateX/Y 2-6 deg) or a push-in (scale 1.00 -> 1.06). Log-zoom springs, damping 1.0 for camera. Transitions are morphs, push-ins or whips, not hard cuts (exception: the twist card at `l4` may hard-cut after the music drop).
- Text enters with the `vis()` blur-spring, exits short and early. Typed captions type at about 22 chars/s and are the captions.
- Real data only: EEG traces from `web/data/trials.bin` (float32 [42,21,480], channel order in trials.json `ch_names`), predictions from trials.json, numbers from `results/metrics.json`. Scalp maps from dark re-plots (see Assets).

## Anchors (provisional, seconds) -> `video/timing.json`
| anchor | word it marks | provisional |
|---|---|---|
| l1 | "This" (L1) | 0.50 |
| was | "Was" (L1) | 3.20 |
| l2 | "I" (L2) | 6.60 |
| people21 | "twenty-one" (L2) | 9.70 |
| l3 | "It" (L3) | 12.40 |
| pct766 | "seventy-six" (L3) | 12.70 |
| classic | "classic" (L3) | 15.00 |
| l4 | "But" (L4) | 18.40 |
| pct798 | "seventy-nine" (L4) | 20.10 |
| checked | "checked" (L4) | 22.20 |
| forehead | "forehead" (L4) | 25.00 |
| eyes | "eyes" (L4) | 26.40 |
| l5 | "The" (L5) | 27.10 |
| glanced | "glanced" (L5) | 31.00 |
| chunk | "chunk" (L5) | 33.60 |
| l6 | "So" (L6) | 36.50 |
| pct766b | "seventy-six" (L6) | 39.40 |
| l7 | "And" (L7) | 41.50 |
| mu | "mu" (L7) | 45.20 |
| l8 | "It's" (L8) | 47.30 |
| medical | "medical" (L8) | 51.60 |
| try | "Try" (L8) | 52.60 |
| vo_end | end of last word | 53.80 |

## Shots
Format: time window | visual + motion | exact on-screen text | data source | audio cue.

**S1 Hook  [0, l2)**
- Visual: two giant real EEG traces, C3 (upper) and C4 (lower), trial index 3 (S54, left), filling 90% of frame width, line width 4 px, mint for C3, light grey for C4. The 3 s trial scrolls right-to-left like a scope at real speed with a 0.4 s lead-in of flat line; a thin vertical "cue" line passes at trial t=0. From frame 0 the trace is already moving (one huge object, no text for the first ~2.7 s). Camera: slow push-in 1.00 -> 1.08 with a 3 deg Y tilt drifting to -2 deg.
- Text: at `was - 0.1` two huge words type/blur in centred over the traces: "LEFT" (left of centre) and "RIGHT?" (right of centre), 170 px, weight 800, with a small "or" (60 px, muted) between. Bottom-left small label from `l1 + 0.6`: "real EEG  ·  C3 / C4  ·  3 seconds" (32 px, muted).
- Data: trials.bin trial 3, channels C3 (ch index 8) and C4 (ch index 12).
- Audio: low soft thump at 0.00 (SFX 1); music starts with a quiet pulse.

**S2 Task  [l2, l3)**
- Visual: camera pulls back; the two traces shrink into rows of a dark rounded card (radius 28, fill `#12161C`, 1 px border `#222833`) that is a cleaned-up, larger version of the demo's EEG panel: 8 rows FC3, C3, CP3, Cz, FC4, C4, CP4, CPz (trials.json `display_channel_idx`), time axis "0 s / 1 s / 2 s / 3 s", cue line. Card fills ~62% of width on the left. To its right a prediction module (also a card): a LEFT <-> RIGHT bar with a mint dot that springs to the model's probability, a verdict line, and a "hit / miss" chip. Four real trials flick through in the same card (content swap with blur, ~0.9 s each, starting `l2 + 0.5`):
  1. trial 3: S54, truth left, model LEFT 99.9%, hit
  2. trial 9: S53, truth right, model RIGHT 93.7%, hit
  3. trial 10: S78, truth left, model RIGHT 57.7%, miss (chip in warm red is NOT allowed here; use muted grey "miss")
  4. trial 30: S79, truth right, model RIGHT 99.5%, hit
- Text: chip on the card top from `l2 + 0.3`: "tiny neural net  ·  1,922 parameters". At `people21 - 0.1` a row of 21 small person dots appears under the cards with the typed caption "21 people it never saw" (72 px).
- Ticker: from `people21 + 0.3` to `pct766 - 0.2` the 21 dots fill one by one (one per test person in the order of metrics.motor.test.per_subject) while a counter beside them counts cumulative correct / trials: final "724 / 945".
- Audio: none extra (music pulse builds slightly).

**S3 Score  [l3, l4)**
- Visual: camera pushes into the counter; it morphs into a hero number "76.6%" (300 px, mint) landing exactly at `pct766 + 0.15` (spring issued 0.3 s early). Under it: "724 of 945 trials  ·  21 unseen people" (40 px, muted).
- At `classic - 0.3` the hero number morphs (shrinks and slides) into the top bar of a 3-bar horizontal chart, bars growing from a shared left edge, value labels inside bar ends, dashed vertical line at 50%:
  - "my model" 76.6% (mint)
  - "classic method (CSP+LDA)" 55.4% (light grey)
  - "guessing" 50.5% (dim grey)
  The CSP bar lands at `classic + 0.2`, guessing bar lands ~0.8 s later.
- Data: metrics.motor.test.accuracy, baselines.csp_lda.accuracy, baselines.chance_majority.accuracy.
- Audio: tick on the 76.6 landing (SFX 2). Music: drops to near silence over [l4 - 0.5, l4).

**S4 Twist  [l4, l5)**
- Visual: hard cut at `l4` to black; typed chapter card centred: "But my first version scored higher." (96 px). At `pct798 - 0.4` the chart returns (morph back in, camera tilting) with a NEW bar above the 76.6 bar: "first version  ·  all 64 channels" growing to 79.8% with a warm red right edge, landing at `pct798 + 0.15`.
- At `checked - 0.1` the camera whips/pushes into a dark scalp map: the 64-channel saliency map (assets/saliency64_dark.png), head ~760 px tall, centred, tilted 4 deg, slow push-in. Typed caption top: "which electrodes did it use most?" (64 px).
- At `forehead - 0.2` the 5 top sensors get ring markers + labels one by one (0.18 s apart): F7, AF8, F8, FT7, FT8 (positions from assets/sensors64.json). At `eyes - 0.1` a simple line-drawn pair of eyes (white strokes, no fill) fades in at the front of the head, just outside the nose, and the caption changes to "right next to the eyes" (warm red underline).
- Data: metrics.test.accuracy, metrics.neuro.saliency_grad_x_input.top5 and .values.
- Audio: whoosh at `l4` after the drop (SFX 3); tick on the 79.8 bar landing (SFX 4); whoosh on the push into the head at `checked` (SFX 5); low hit when the eye region lights (SFX 6) at `forehead`.

**S5 Why  [l5, l6)**
- Visual: a clean diagram card: a wide flat "screen" rectangle with a target (filled circle) appearing on its LEFT side at `l5 + 0.3`, then on its RIGHT side at `l5 + 1.6`. Below it the same line-drawn eyes; their pupils glance toward the target each time (spring, slight overshoot). Camera slow drift right.
- Text: typed caption at `l5 + 0.2`: "the target sat on one side of the screen" (64 px). At `glanced - 0.1`: "people glance at it" replaces it.
- At `chunk - 0.6` two evidence chips spring in under the diagram (44 px, real numbers):
  - "only the eye channels: 62.3%"
  - "64-ch model, frontal channels zeroed: 62.1%"
  Then at `chunk + 0.4` big line: "It was partly watching the eyes." (90 px, warm red on "eyes").
- Data: baselines.eye_proxy_lda.accuracy, neuro.frontal_zeroed_accuracy.
- Audio: no SFX (budget). Music swells slightly here.

**S6 Retrain  [l6, l7)**
- Visual: a dark head outline with all 64 sensor dots (sensors64.json), front at top. At `l6 + 0.4` the 43 non-motor dots dim to 15% and shrink, the 21 motor dots (FC5..CP6, trials.json ch_names) turn mint and pulse once, left to right, as a band across the middle. Caption typed: "retrained on 21 motor-cortex channels only" (64 px).
- At `pct766b - 0.3` the "76.6%" hero number comes back (same element as S3, morphs in from top right), landing at `pct766b + 0.15`, with "same model, no eye channels" (40 px, muted) under it.
- Data: motor.data.n_channels, motor.test.accuracy.
- Audio: tick on the 76.6 return (SFX 7).

**S7 Payoff  [l7, l8)**
- Visual: the head morphs into the big brain-data map (assets/erd_mu_dark.png), head ~860 px tall, blue patch over the left motor area (C3), red over the right (C4). Camera: slow push-in 1.00 -> 1.07 and a gentle 5 deg orbit tilt. C3 and C4 get ring markers + labels: "C3  -0.14" and "C4  +0.20".
- Text: top caption typed at `l7 + 0.3`: "brain data: mu rhythm (8-13 Hz)" (60 px). Small sub-label (34 px, muted): "right-fist minus left-fist trials, 66 training people". At `mu + 0.3` caption below the head: "one hand imagined, the other side goes quiet" (64 px).
- Data: neuro.erd.mu.values, neuro.erd.mu.C3 / C4.
- Audio: shimmer/chime when the map lands at `l7 + 0.2` (SFX 8, signature). Music warm swell.

**S8 Limit  [l8, try - 0.2)**
- Visual: the map pulls back and fades; short title-card lines on black, typed one after another, 76 px, centred, slow push-in:
  - "A replay of recorded lab data."
  - at `medical - 1.2`: "Not a live headset. Not a medical device."
- Audio: music thins.

**S9 End  [try - 0.2, vo_end + 2.4]**
- Visual: name only: "Which hand is this brain imagining?" (92 px, weight 700, white) centred, with the URL under it "saamirkhrl.github.io/which-hand-eeg" (44 px, mint). Very slow push-in. Last 0.4 s fade to black.
- Audio: music tail, no new SFX. Fade out over the last 1.5 s.

## SFX list (8 total, felt not noticed; each peaks >= 12 dB under the voice peak)
1 thump `0.00` · 2 tick `pct766 + 0.15` · 3 whoosh `l4` · 4 tick `pct798 + 0.15` · 5 whoosh `checked - 0.1` · 6 low hit `forehead` · 7 tick `pct766b + 0.15` · 8 shimmer `l7 + 0.2`

## Music
Original, synthesized or Layman `make_music.py`. Calm, minimal, modern (soft pulse/pad, about 90-100 BPM feel). Under the voice at roughly -26 dB to -22 dB relative to voice (voice dominant). Shape: quiet pulse 0-18; near silence over [l4 - 0.5, l4]; tense low swell through S4-S5; settle in S6; warm swell at S7 (l7); thin in S8; tail and fade on S9. No copyrighted material.

## Assets to produce (V1)
- `assets/fonts/` Inter woff2/ttf + its OFL licence.
- `assets/saliency64_dark.png`, `assets/erd_mu_dark.png`: re-plots of the same data with `train/figures.py` `topomap()` (same cmap and vlim as the original figures), transparent background, head outline and sensors in light grey `#C8CED6`, no title, no colourbar, 1400x1400. Values: metrics.neuro.saliency_grad_x_input.values and metrics.neuro.erd.mu.values (64 channels, same channel order the pipeline uses). Needs MNE: run on the PC in `C:\box\work\neuroai\.venv`. Fallback if that fails: circle-crop the head from results/figures/model_saliency.png and web/data/erd_mu.png and place them as light discs.
- `assets/sensors64.json`: 2D positions of the 64 sensors in the SAME pixel frame as the dark maps (so markers sit exactly on the dots), plus channel names.
- `assets/trials_subset.json`: the EEG samples for trials 3, 9, 10, 30 (8 display channels + C3/C4), downsampled is fine, plus their labels and probs.
