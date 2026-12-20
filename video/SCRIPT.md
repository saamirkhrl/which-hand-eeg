# Demo video script: Which hand is this brain imagining?

About 56 s, 1920x1080, no face. Voice: Samir's cloned ElevenLabs voice. Pace about 182 wpm.
Numbers are written as words so the TTS and the word alignment match.

## Voiceover (one continuous take)

L1. This is three seconds of real brain signal. Was this person imagining their left fist, or their right?

L2. I built a tiny neural network to guess, and tested it on twenty-one people it never saw.

L3. It got seventy-six point six percent right. The classic method gets fifty-five, and guessing gets about fifty.

L4. [pause] But my first version scored higher, seventy-nine point eight. Then I checked which electrodes it used most. They were on the forehead, right next to the eyes.

L5. The target was on one side of the screen, so people probably glanced at it, and I think a good chunk of that score was eye movement.

L6. So I retrained it on only the motor cortex channels. That's the seventy-six point six.

L7. [pause] And the raw data matches the textbook: imagining one hand lowers the mu rhythm on the other side.

L8. It's a replay of lab data, not a live headset, and not a medical device. Try it in your browser.

(158 words. `[pause]` = short pause tag, at most 2.)

## Every number, traced

| Said / shown | Value | Source |
|---|---|---|
| three seconds | window 0-3 s | metrics.data.window_s |
| twenty-one people it never saw | 21 test subjects | metrics.splits.test (len 21) |
| 724 / 945 | correct / trials | metrics.motor.test.n_correct, n_trials |
| seventy-six point six | 76.6% | metrics.motor.test.accuracy 0.76614 |
| 1,922 parameters | motor model size | metrics.motor.model.n_params |
| classic method fifty-five | 55.4% | metrics.baselines.csp_lda.accuracy 0.55450 |
| guessing about fifty | 50.5% | metrics.baselines.chance_majority.accuracy 0.50476 |
| seventy-nine point eight | 79.8% | metrics.test.accuracy 0.79788 (64 channels) |
| top 5: F7 AF8 F8 FT7 FT8 | saliency top 5 | metrics.neuro.saliency_grad_x_input.top5 |
| eye channels only 62.3% | eye-proxy LDA | metrics.baselines.eye_proxy_lda.accuracy 0.62328 |
| frontal zeroed 62.1% | 64-ch model, 19 frontal channels zeroed | metrics.neuro.frontal_zeroed_accuracy 0.62116 |
| 21 motor channels | motor-only input | metrics.motor.data.n_channels |
| C3 -0.14, C4 +0.20 | mu power, right minus left imagery | metrics.neuro.erd.mu.C3 / C4 |
| per-person ticker | 21 per-subject correct counts summing to 724 | metrics.motor.test.per_subject[*].correct |
| demo trials shown | S54 left 99.9% hit, S53 right 93.7% hit, S78 left -> guessed right 57.7% miss, S79 right 99.5% hit | web/data/trials.json trials 3, 9, 10, 30 |

Claims kept inside the README: "probably glanced", "I think a good chunk", offline replay, not a medical device.
