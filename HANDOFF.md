# Handoff (2026-12-20)

Status: finished and submitted. Samir submitted the Devpost entry himself on 2026-12-20.

- Hackathon: NeuroAI Hackathon, https://neuroai-hackathon.devpost.com/ (deadline 2026-12-27 11:45pm EST, winners 2026-12-31). The entry can be edited until the deadline.
- Devpost draft/edit page: https://devpost.com/submit-to/32274-neuroai-hackathon/manage/submissions/1357766-which-hand-is-this-brain-imagining/project_details/edit
- Code: https://github.com/saamirkhrl/which-hand-eeg (branch main)
- Live demo: https://saamirkhrl.github.io/which-hand-eeg/ (served from the gh-pages branch, which is a subtree of web/; after changing web/ run `git subtree push --prefix web origin gh-pages`)
- Video: https://youtu.be/XoBtrYAjDGk (unlisted, channel @suhmer). Source in video/, final file video/out/which-hand-eeg.mp4, copy at ~/Desktop/which-hand-eeg.mp4.
- Training files, dataset and Python venv are on the PC at C:\box\work\neuroai (about 800 MB). No job is registered or running there. Delete that folder only if Samir says so.

Not verified:
- Nobody on the build side listened to the video's audio; it was checked by transcript and loudness measurement only.
- The public Devpost project page was not opened after submission.
- pytest runs on the PC only (the Mac has no torch or mne).

Possible follow-ups if Samir asks:
- Re-render the video with SUB=8 in video/tools/render.mjs if the fast EEG scroll in the first seconds looks doubled (about 7 more minutes on the PC).
- ForgeHacks is a separate project in /Users/samir/Documents/usaco-coach and is not part of this repo.
