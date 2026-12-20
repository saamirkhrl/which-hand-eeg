# Which hand is this brain imagining?

A small neural network that reads 3 seconds of EEG and guesses whether someone was imagining squeezing their left or right fist. It gets 76.6% right (724 of 945 trials) on 21 people it never saw during training, with a 95% CI of 70.3-82.4% from resampling people. Chance is about 50%. The demo replays recorded trials and runs the model in the browser: https://saamirkhrl.github.io/which-hand-eeg/

![results](results/figures/eye_check.png)

## Run it

```
pip install -r requirements.txt
python -m train.run_all
python -m train.evaluate --check
python -m pytest -q tests
```

`run_all` downloads the dataset through MNE, trains everything and writes `results/metrics.json`, the figures and the demo files in `web/data/`. I ran it on a CPU-only Windows PC. For the demo:

```
python3 -m http.server --directory web
```

Then open http://localhost:8000. It needs internet once, because ONNX Runtime Web loads from a CDN. Add `?fast=1` to play all 42 trials in a few seconds. `node tools/web_check.mjs web results/demo.png` is the headless check I used (needs Playwright). In the final run it played 42 of 42 trials, 32 correct, and the browser output matched PyTorch to 6e-7.

## How it works

The data is the PhysioNet EEG Motor Movement/Imagery set. I used the three runs where a target shows up on the left or right and the person imagines clenching that fist. After dropping 6 people with recording problems, 103 are left. I split them by person: 66 for training, 16 for validation (picking when to stop), 21 for testing. Nobody shows up in two groups.

Each run is filtered to 4-40 Hz, re-referenced to the average, and cut into a 3 second window after the cue. The model is EEGNet-8,2, a tiny convolutional network from Lawhern et al. The final one has 1922 parameters and only sees 21 channels over the motor cortex. Seed 0 is the main model. I also trained seeds 1 to 4 to see the spread, and never picked by test score.

## What went wrong first

My first model used all 64 channels and scored 79.8% (CI 75.0-84.4%), which looked better. Then I checked which channels it relied on. The top 5 by saliency were F7, AF8, F8, FT7 and FT8. Those are on the forehead, next to the eyes. The target is on the left or right of the screen, so people probably glance toward it, and sideways eye movement shows up big on those channels.

So I ran some checks. A simple classifier that only sees three left-minus-right frontal channel pairs scores 62.3%. Zeroing the 19 frontal channels in the 64-channel model drops it to 62.1%. Zeroing the 21 motor channels barely changes it (76.8%). My read is that a good chunk of the 79.8% came from eye movement. I can't prove that, since nobody recorded eye tracking.

I then trained the same model on only the 21 motor channels. It got 76.6%, and that's the number above and the model in the demo. I'd set the rule beforehand: use it if it beats CSP+LDA and its CI stays above 50%.

One thing to be upfront about. I added the eye checks after looking at the 64-channel model's saliency on the test people, and the rule compares test accuracies. Hyperparameters were fixed from the start, early stopping used validation loss only, and each model was scored on the test people once. To see if the checks depended on the test people, I repeated them on the 16 validation people. The saliency top 5 was the same set of frontal channels. Zeroing frontal channels dropped validation accuracy from 82.5% to 64.7%. The motor model (81.7%) still beat CSP+LDA (59.9%) there too.

## Other numbers

CSP+LDA, the classic method, got 55.4% (CI 52.0-59.3%). I didn't tune it, so it's a low bar. Always guessing the bigger class gets 50.5%.

The motor model varies a lot by person. The median is 77.8%, the best person is 100% and the worst is 44.4%, which is below chance. 17 of 21 people are above chance (p < 0.05, tested one at a time). It does better on right-fist trials (81.8% of them right) than left (71.5%). Over 5 seeds the motor model averages 76.0% (sd 1.3) and the 64-channel one 79.7% (sd 0.8).

## Does it use the expected brain signal?

Partly. Imagining a hand movement should lower mu power (8-13 Hz) over the opposite side of the motor cortex. In the training people's raw data, right minus left mu power is -0.14 at C3 and +0.20 at C4 (log power), which is the expected direction. 78.8% of training people show it.

For the motor model, the top 5 channels by mu-band importance are CP4, C3, CP3, CP1 and CP2, so C3 is there (rank 2 of 21). C4 is ranked last, 21 of 21. I can't explain that lopsidedness. The most important band was high beta (20-30 Hz), not mu, and removing any one band changes accuracy by 1.6% or less, so it isn't leaning hard on one rhythm. Its saliency top 5 is FC6, FC5, C6, FC3 and FC4, the outer front edge of the motor strip. A bit of eye signal could still be leaking in there.

![mu maps](results/figures/side_by_side.png)

## Limits

It's an offline replay of lab data, not a live headset. Only imagined fists, two classes, a 3 second window, a 64-electrode lab cap and about 45 trials per person. The 42 demo trials are the first left and first right trial of each test person, nothing hand-picked, but 42 is small. Not a medical device. If I did more, I'd record eye movement directly and try fewer, dry electrodes.

## Files

`train/` holds the pipeline, `tests/` the pytest checks, `results/` the metrics, models and figures, `web/` the demo, `tools/` the headless check. `EXPLAIN.md` walks through every part in plain words and `SUBMISSION.md` is the Devpost text.

## Credits

Data: EEG Motor Movement/Imagery Dataset, Schalk, G. (2009), version 1.0.0, PhysioNet, https://doi.org/10.13026/C28G6P. It was recorded with BCI2000 (Schalk et al. 2004, IEEE TBME 51(6):1034-1043) and hosted on PhysioNet (Goldberger et al. 2000, Circulation 101(23):e215-e220). License: Open Data Commons Attribution License v1.0, see https://physionet.org/content/eegmmidb/1.0.0/.

EEGNet: Lawhern et al. 2018, J. Neural Eng. 15(5):056013. Mu desynchronization: Pfurtscheller and Lopes da Silva 1999, Clin. Neurophysiol. 110(11):1842-1857. Tools: MNE-Python (Gramfort et al. 2013, Front. Neurosci. 7:267), PyTorch, scikit-learn, NumPy, SciPy, Matplotlib, ONNX and ONNX Runtime Web. I used Claude Code (Anthropic) as a coding assistant.
