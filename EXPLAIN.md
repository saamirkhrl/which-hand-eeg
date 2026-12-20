# EXPLAIN: how every part works

This is my walkthrough of the project in plain words, so I can answer questions about any piece of it.

## EEG

EEG is a cap of electrodes that picks up tiny voltages (microvolts) from big groups of neurons firing together. It can't see single neurons and the skull blurs everything. What it's good at is timing and rhythms: how strong a wave of some frequency is, and roughly where on the head. This dataset has 64 channels sampled 160 times a second.

## The dataset

PhysioNet EEG Motor Movement/Imagery Dataset: 109 volunteers recorded with the BCI2000 system. I used runs 4, 8 and 12. In those runs a target shows up on the left or right of a screen and the person imagines opening and closing that fist without moving. That's about 45 trials per person. Label 0 is left, 1 is right.

I dropped 6 people. 88, 92 and 100 were recorded at 128 Hz instead of 160, 104 has broken runs, and 38 and 89 are commonly left out in other work because of recording problems. That leaves 103. The license is Open Data Commons Attribution License v1.0.

## Mu rhythm and ERD

When the motor cortex is idle it makes a steady 8-13 Hz rhythm called mu. When you move, or only imagine moving, it gets weaker. That drop is called event-related desynchronization, or ERD (Pfurtscheller and Lopes da Silva, 1999).

The left half of the brain controls the right side of the body. So imagining the right hand weakens mu over the left motor cortex, near electrode C3, and imagining the left hand weakens it near C4. The effect is crossed.

I measured it straight from the data with no model, using only the training people. For each person I took log band power from 0.5 to 3 seconds after the cue, right-hand trials minus left-hand trials, then averaged over people. The expected result is negative at C3 and positive at C4. I got -0.14 at C3 and +0.20 at C4, and 78.8% of training people show the expected direction.

## Preprocessing

I loaded each of the three runs separately and filtered each one before joining anything. Joining first would put a fake jump at the seam and the filter would smear it.

Then I gave the channels names and positions, subtracted the average of all channels from each channel (the average reference, because EEG is always measured against some reference), and band-passed 4-40 Hz. Below 4 Hz is mostly drift and slow eye movement. Above 40 Hz is mostly muscle and mains noise. Mu and beta sit inside.

Next I cut a window from 0 to 3 seconds after the cue, 480 samples per channel. Last, I divided everything by one number, the standard deviation of the training people's data. It has to come from training people only, otherwise information from the test people leaks in. The same number is used for validation, test and the demo.

## EEGNet, layer by layer

EEGNet-8,2 (Lawhern et al. 2018) is tiny. The 64-channel version has 2610 parameters and the motor-only one I ended up using has 1922.

First, a temporal convolution: 8 filters, each 64 samples (0.4 s) long, slide along time on every channel. They learn frequency bands, like a band-pass filter the network tunes itself. Batch norm follows.

Second, a depthwise spatial convolution. For each of the 8 temporal filters there are 2 filters that combine all the channels at once. These learn scalp patterns, something like "C3 minus C4". That gives 16 maps. Then batch norm, an ELU activation, average pooling by 4 in time, and dropout of 0.25.

Third, a separable convolution. A length-16 time convolution on each map, then a 1x1 convolution that mixes the 16 maps into 16 new ones. Batch norm, ELU, pooling by 8, dropout 0.25.

Last, the result is flattened (16 x 15 = 240 numbers) into a linear layer with 2 outputs. Softmax turns those into probabilities for left and right. After every update I clip the weights of the spatial filters (max norm 1.0) and the last layer (0.25), which keeps them small.

## Training, and why I split by person

Adam, learning rate 0.001, batches of 64, up to 150 epochs, stop if validation loss hasn't improved for 20 epochs, then go back to the best epoch. No augmentation. The 64-channel model stopped after 60 epochs (best was 40) and the motor model after 96 (best was 76).

The split is by person: 66 train, 16 validation, 21 test. If trials from one person were in both train and test, the model could learn that person's brain and the score would be too high. A new user is a new person, so the test has to be new people too. Test people are never loaded during training. Validation people only decide when to stop.

## What the numbers mean

Accuracy is the fraction of trials guessed right. The classes are balanced, so 50% is chance. The motor model gets 76.6%.

The 95% confidence interval (70.3-82.4%) comes from resampling whole people with replacement 10,000 times and recomputing accuracy. The middle 95% of those is the interval. I resample people and not trials because trials from one person aren't independent of each other. The interval sits well above 50%, so this is unlikely to be luck.

The confusion matrix has true hand on the rows and the guess on the columns. For the motor model, 341 true-left trials were called left and 136 were called right. For true-right, 85 were called left and 383 right. So it does better on right fists (81.8%) than left (71.5%).

The per-person spread: the median is 77.8%, the best person is 100% and the worst is 44.4%. A one-sided binomial test per person says 17 of the 21 are above chance at p < 0.05. For some people the mu change is weak and nothing works well.

For the seed sweep I trained 5 times with different random seeds. The motor model averages 76.0% with sd 1.3, the 64-channel one 79.7% with sd 0.8. The main model is always seed 0. I didn't pick the best one.

## CSP + LDA

This is the classic baseline. CSP (common spatial patterns) finds channel combinations whose power differs most between the two classes. I used 6 of them on 8-30 Hz data, took log power and fed it into LDA, a simple linear classifier. It's fit on training people only. I didn't tune it. It scored 55.4%, so it's a low bar, and I'd say that out loud if asked. Always guessing the bigger class scores 50.5%.

## Confounds and shortcuts

A confound is something tied to the label that isn't what you meant to measure. A shortcut is when the model uses it. The standard example is a model that seems to spot pneumonia but is reading the hospital tag on the X-ray.

Here the label is left or right fist imagery, and the target is on the left or right of the screen. If a person glances toward it, their eyes move sideways. The eye acts like a small battery, so the voltage on forehead channels like F7 and F8 swings a lot, much more than the mu change over the motor cortex. A model could score well by reading just that.

My first model, on all 64 channels, scored 79.8%. Its saliency top 5 was F7, AF8, F8, FT7 and FT8, all near the eyes. That's a warning sign and not proof. So I ran checks. A classifier on only three left-minus-right frontal channel pairs got 62.3%. Zeroing the 19 frontal channels dropped the model to 62.1%. Zeroing the 21 motor channels left it at 76.8%. Then I trained a model that never sees the frontal channels, and got 76.6%.

The rule for which model goes in the demo was set beforehand: use the motor model if it beats CSP+LDA and its CI lower end is above 50%. It did, so the demo uses it.

I need to be honest about one thing. I added these checks after looking at the 64-channel saliency on the test people, and the rule compares test accuracies. So I repeated the checks on the 16 validation people only. Same frontal channels in the saliency top 5, frontal zeroing dropped validation accuracy from 82.5% to 64.7%, and the motor model (81.7%) beat CSP+LDA (59.9%). That doesn't remove the issue, but it shows the answer wasn't driven by the test people.

Nobody recorded eye movements, so all of this is evidence and not proof.

## Looking inside the model

For band removal I filtered out one band (theta, mu, low beta, high beta or low gamma) on all channels of the test trials and measured how much the probability for the true class dropped. For the motor model the biggest drop was high beta (20-30 Hz) at 1.6% accuracy. No single band matters a lot, so it spreads its bets.

For channel removal I zeroed out one channel at a time, or removed only its mu band, and measured the drop. The motor model's mu importance top 5 is CP4, C3, CP3, CP1 and CP2. C3 is rank 2 of 21, which fits the textbook story. C4 is rank 21 of 21, and I can't explain that.

Saliency (gradient times input) shows how much a small change at each channel would change the predicted score. The motor model's top 5 is FC6, FC5, C6, FC3 and FC4, the outer front edge of the motor strip. That's close enough to the face that some eye signal might still get in. These are correlations. They show what the model is sensitive to, not that it thinks like a brain.

For the 64-channel model, the motor strip carried 78.4% of the mu importance (random would be 32.8%), but the band that mattered most was theta, not mu or beta.

## How the demo works

The page loads `data/trials.json` (labels, the PyTorch probabilities, file names) and `data/trials.bin` (42 test trials as raw float32, scaled like the training data). It loads `data/model.onnx` with ONNX Runtime Web, which runs in WebAssembly on your own CPU, so nothing gets sent anywhere.

For each trial it feeds in a 21 x 480 array, gets two numbers, runs softmax in JavaScript, and compares with the PyTorch probabilities in the JSON. The biggest difference in the last run was under 1e-6. If the ONNX part fails, it falls back to the saved probabilities and shows "precomputed".

The 42 trials are the first left and first right trial of each test person, shuffled with a fixed seed, so I didn't pick them. 32 of the 42 are right. The ball moves by P(right) minus P(left).

## Questions I might get

Is 50% chance? Yes, the classes are balanced. The model is at 76.6% on people it never saw.

Why not higher? EEG from a new person is noisy, and motor imagery is weak in some people. Mixing trials from the same person into train and test would give a higher number, but it wouldn't say how a new user does.

Is it reading minds? No. It picks up a power change over the motor cortex while someone imagines a fist, plus whatever else correlates with the label.

Is the 79.8% number fake? No, it's a real score on unseen people. It probably includes eye movement, which is why I report both and use the motor-only model.

How do you know the motor model isn't using eyes? I don't, fully. It can't see the forehead channels, but its saliency is on the outer front edge of the strip, so some leakage is possible.

Why EEGNet? It's small, which suits a few hundred trials per person, and its layers match how EEG is analysed: frequency filters, then spatial filters.

Why compare to CSP+LDA? It's the usual method for this task. It scored only 55.4% and I didn't tune it, so beating it isn't a big claim by itself. The 62.3% eye-proxy and the 50.5% majority guess are the other bars.

Was the test set used to choose anything? Early stopping and hyperparameters, no. But the eye checks and the demo rule did come after I saw test saliency, and I repeated them on validation people to check.

Does it work live? No, it replays recorded data.

What's the data license? Open Data Commons Attribution License v1.0, credited in the README.
