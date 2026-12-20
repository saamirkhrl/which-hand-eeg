# Submission text (Devpost)

## Description

Some people can't move their arms or hands. If a computer could tell what hand they're trying to move just from their brain activity, they could control a cursor or a device with it. One way to do that is motor imagery: you imagine squeezing a fist and the EEG over your motor cortex changes in a way a computer can pick up.

The catch is that a lot of demos train and test on the same person, which flatters the numbers. A new user is a new person. So I trained on 66 people, used 16 more to decide when to stop training, and tested on 21 people the model had never seen.

The final model looks at 3 seconds of EEG and says whether the person imagined their left or right fist. It gets 76.6% (724 of 945 trials, 95% CI 70.3-82.4% from resampling people). The classic method I compared against, CSP+LDA, got 55.4%, and guessing gets about 50.5%. There's also a browser demo where the model runs inside the page and you can watch it go through 42 test trials.

## Neuroscience and AI Connection

When you imagine moving your right hand, the 8-13 Hz mu rhythm over the left motor cortex (around electrode C3) gets weaker. For the left hand it's the other way around, around C4. This drop is called event-related desynchronization. In the raw data from the 66 training people, right minus left mu power is -0.14 at C3 and +0.20 at C4 (log power), the expected direction, and 78.8% of those people show it.

The AI part is EEGNet, a small convolutional network made for EEG. Its first layer learns frequency filters and the next learns how to combine electrodes, which is close to how people analyse EEG by hand. The final model has 1922 parameters.

The part that surprised me: my first model used all 64 electrodes and scored 79.8% (CI 75.0-84.4%). Higher than the final one. But its saliency top 5 was F7, AF8, F8, FT7 and FT8, which sit next to the eyes. In this dataset the target appears on the left or right of the screen, so people probably look toward it, and sideways eye movement is a big signal on those channels.

I checked it a few ways. A classifier that only sees three left-minus-right frontal channel pairs gets 62.3%. Zeroing the 19 frontal channels drops the 64-channel model to 62.1%, while zeroing the 21 motor channels leaves it at 76.8%. So I think a good part of that 79.8% was eye movement, though I can't prove it without eye tracking. I then trained the same model on only the 21 motor-cortex channels. That's the 76.6% model and the one in the demo, chosen by a rule I wrote down first (beat CSP+LDA, and a CI above 50%).

Did the model use the motor signal? Partly. Its mu-band importance puts CP4, C3, CP3, CP1 and CP2 on top, with C3 at rank 2 of 21, but C4 is last, and I can't explain that. Its most important band was high beta (20-30 Hz), not mu, though no single band matters much (1.6% or less). Its saliency top 5 is FC6, FC5, C6, FC3 and FC4, the outer front edge of the motor strip, so some eye signal could still leak in.

## Methodology

Data is the PhysioNet EEG Motor Movement/Imagery set, runs 4, 8 and 12, 64 channels at 160 Hz. Six people were dropped for recording problems, which leaves 103. I filtered each run to 4-40 Hz, used an average reference, and cut a 3 second window starting at the cue. The scaling number came from training people only. The split is by person: 66 train, 16 validation, 21 test, 2970 / 720 / 945 trials.

The model is EEGNet-8,2 in PyTorch with Adam and early stopping on validation loss. Hyperparameters were fixed before any results. The main model is seed 0. I trained seeds 1 to 4 only to show spread (motor model mean 76.0%, sd 1.3; 64-channel mean 79.7%, sd 0.8) and no seed was picked by test score.

For the brain checks I made maps of mu power from the raw data, removed frequency bands and single channels at test time, and computed gradient-times-input saliency.

One disclosure. I added the eye checks after looking at the 64-channel saliency on the test people, and the demo rule compares test accuracies. Each model was still scored on the test people once. To check, I repeated the checks on the validation people only. The frontal saliency top 5 held up, zeroing frontal channels dropped validation accuracy from 82.5% to 64.7%, and the motor model (81.7%) still beat CSP+LDA (59.9%).

For the demo, I exported the model to ONNX. The page runs it with ONNX Runtime Web and compares against the PyTorch output on all 42 trials. The biggest difference was about 6e-7.

## Potential Impact

Motor imagery interfaces are one route to assistive control for people who can't move, like steering a cursor without muscles. A model that works on a new person without retraining would cut setup time.

This is far from that. It's an offline replay. It only handles imagined fists, two classes, in a lab with a 64-electrode lab cap and about 45 trials per person. Results vary a lot by person: the median is 77.8%, the best is 100%, the worst is 44.4%, and 17 of 21 people are above chance. 76.6% isn't enough for real control. The eye-movement result is also a warning for anyone reading EEG results: a good score doesn't mean the model is reading the brain signal you hoped for.

## Acknowledgements

Data: EEG Motor Movement/Imagery Dataset, Schalk, G. (2009), version 1.0.0, PhysioNet, https://doi.org/10.13026/C28G6P. Recorded with BCI2000 (Schalk et al. 2004, IEEE TBME 51(6):1034-1043); PhysioNet is Goldberger et al. (2000), Circulation 101(23):e215-e220. License: Open Data Commons Attribution License v1.0, https://physionet.org/content/eegmmidb/1.0.0/.

EEGNet: Lawhern et al. (2018), J. Neural Eng. 15(5):056013. Mu desynchronization: Pfurtscheller and Lopes da Silva (1999), Clin. Neurophysiol. 110(11):1842-1857. MNE-Python (Gramfort et al. 2013, Front. Neurosci. 7:267), PyTorch, scikit-learn, NumPy, SciPy, Matplotlib, ONNX and ONNX Runtime Web. I used Claude Code (Anthropic) as a coding assistant.
