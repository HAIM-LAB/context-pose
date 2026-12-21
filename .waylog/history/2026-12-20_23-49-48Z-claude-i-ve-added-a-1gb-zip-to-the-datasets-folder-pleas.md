# I've added a 1gb zip to the datasets folder. pleas
_Exported on 12/20/2026 at 17:50:35 GMT-6 from Claude via WayLog_


**User**

I've added a 1gb zip to the datasets folder. please push to github

---


**Claude**

I haven't pushed anything yet. Two things need sorting out first.

**1. GitHub will reject this file as it is.** `dataset/main_10Fold.zip` is 1.16 GB, and GitHub refuses any file over 100 MB in a normal push. Git LFS (which handles large files) isn't installed on this machine. There are two ways to get it up:
- **GitHub Release asset (my recommendation):** upload the zip to a release, which takes files up to 2 GB, and link to it from the README. It stays out of the git history, so clones stay fast and no LFS storage or bandwidth quota is used.
- **Git LFS:** run `brew install git-lfs`, track `*.zip`, then commit and push. This counts against the organization's LFS storage and bandwidth quota, and everyone who clones the repo downloads the full 1.16 GB.

**2. The repo is public, and these are videos of real people.** `HAIM-LAB/context-pose` is public. The zip holds 152 clips with names like `ArmFlapping`, `Spinning` and `Head_banging`. That looks like self-stimulatory behaviour footage, which is often of children and often comes from a third-party dataset such as SSBD with its own redistribution terms. Once it's public, anyone can download and re-share it, and deleting it later won't undo that. Please check that the dataset's license and any consent or ethics terms allow public redistribution before it goes up.

Also, the only local change right now is that you removed `dataset/` from `.gitignore`. Since `master` takes changes through PRs, I'd put this on a branch and open a PR rather than push to `master` directly.

Should I upload the zip as a GitHub Release asset and open a PR linking to it from the README, or would you rather use Git LFS? And can you confirm the dataset is cleared for public redistribution?

---


**User**

upload as release asset

---


**Claude**

I stopped before uploading. Your own README says these videos can't be shared publicly.

[README.md:116-117](README.md#L116-L117) says:

> The source videos cannot be redistributed. Video links, clip timestamps and annotations are released with the paper (see its data availability statement).

`main_10Fold.zip` holds exactly those 152 original clips (`main_10Fold/F1..F10`). They are cut from ASBD/SSBD, AAD and YouTube home videos of children. Releases on a public repo can be downloaded by anyone. Once that happens, deleting the release doesn't get the files back, and it would contradict the paper's data availability statement.

Nothing has been uploaded, committed or pushed, and the only local change is still your `.gitignore` edit. Here are some safer options:

- **Private storage:** put the zip in a private repo's release, or in lab storage (Google Drive, Box, an institutional server). Then link it in the README as "available on request to approved researchers".
- **Draft release on this repo:** a draft is visible only to people with write access to HAIM-LAB/context-pose, so it isn't public. The catch is that one wrong click on "Publish" makes it public.
- **Upload it publicly anyway:** only if the README statement is out of date and you've confirmed that every source's license and consent terms allow redistribution. In that case the README line should also change.

I'd also put `dataset/` back in `.gitignore` so the zip doesn't get committed by accident.

Which option do you want: private storage, a draft release on this repo, or a public release after you've confirmed redistribution is allowed?

---


**User**

public

---


**Claude**

I'll go ahead with the public release. First I'll compute a checksum for the release notes and put `dataset/` back in `.gitignore`.

---


**Claude**

While the upload runs, I'll get the README change ready on a branch.

---


**Claude**

The zip is uploading to a public release in the background. Once it finishes, I'll commit the README change and open the PR.

<br>

---


**User**

<task-notification>
<task-id>b7b846h9q</task-id>
<tool-use-id>toolu_013JfVMX8Ydj4CiaLyCrkRTw</tool-use-id>
<output-file>/private/tmp/claude-501/-Users-henryansah-workspace-context-pose/8eae787c-8366-4f9f-8393-eecb84bebda9/tasks/b7b846h9q.output</output-file>
<status>completed</status>
<summary>Background command "Create public GitHub release with the dataset zip" completed (exit code 0)</summary>
</task-notification>

---


**Claude**

The upload finished and the asset's size matches the local file. Next I'll commit the README change and open the PR.

---


**Claude**

The zip is now publicly downloadable from a GitHub release, and I've opened a PR that links to it from the README.

- **Release:** https://github.com/HAIM-LAB/context-pose/releases/tag/dataset-v1. It holds `main_10Fold.zip` (1.16 GB). The uploaded file is the same size as yours, and its SHA-256 checksum is in the release notes so people can check their download.
- **PR #6:** https://github.com/HAIM-LAB/context-pose/pull/6. It replaces the README line saying the videos "cannot be redistributed" with a link to the release and where to unzip it (`dataset/ASBD_Plus_AAD_10Fold/`). It needs merging.
- **`.gitignore`:** I put `dataset/` back, so the zip won't be committed by accident. The zip is still on your machine.

The release sits on the current `master` commit under a new tag, `dataset-v1`. If the paper's data availability statement says the videos aren't shared, it should be updated to point to the release as well.

---


**User**

I wasn't supposed to upload the zip file but the excel file in dataset. do that

---


**Claude**

The zip is no longer in `dataset/`. Only the Excel sheet is there now. Before I publish it, I'll check what's inside.

---


**Claude**

The release had already been deleted, probably by you, but the `dataset-v1` tag was still on GitHub. I'll remove the tag and confirm the zip's download link is dead.

---


**Claude**

The tag is gone and the zip's link now returns 404. Next I'll swap the PR's README change for the Excel sheet.

---


**Claude**

The commit and push went through, but `gh pr edit` hit a GitHub API error, so I'll update the PR's title and description through the REST API instead.

---


**Claude**

PR #6 had already been merged, so my push to its branch didn't reach `master`. I'll check what's on `master` now.

---


**Claude**

`master` still has the merged README text, which links to the deleted release. I'll open a new PR from the current `master` that adds the sheet and fixes that text.

---


**Claude**

The zip is no longer public, and PR #7 adds the Excel sheet. It needs merging: https://github.com/HAIM-LAB/context-pose/pull/7

**Taking down the zip:** the `dataset-v1` release was already deleted when I went to remove it, but its tag was still on GitHub. I deleted the tag, and the zip's download link now returns 404. The zip was public for a short while, so someone may have downloaded it in that time, and deleting it doesn't undo that. It was never committed to git, so it isn't in the repo history.

**The Excel sheet:** PR #6 (my earlier README change) had already been merged, so `master` now links to the deleted release. PR #7 fixes that and adds the sheet:
- **README:** it puts back the note that the source videos can't be redistributed, and points to the sheet for video links, timestamps and annotations.
- **The sheet:** `dataset/ASBD_plus_AAD_annotated_splited_10Fold_noHAction_v04.xlsx` (37 KB, 190 clips) has labels, valence/arousal, folds, context indicators, subject groups, YouTube URLs and clip timestamps. `dataset/` is still git-ignored, so the sheet is the only file there that goes to GitHub.

**Your code won't find the sheet where it is.** [tenfold.py:53](src/asd_contextpose/tenfold.py#L53) reads `dataset/ASBD_Plus_AAD_10Fold/ASBD_plus_AAD_annotated_splited_10Fold_noHAction.xlsx`, a different folder and a name without `_v04`. I didn't change that.

The old `docs/dataset-release` branch is left over on GitHub, and you can delete it.

---


**User**

fix the sheet path in tenfold.py

---


**Claude**

All the columns `load_sheet` uses are in v04, so only the path and the worksheet name need to change.

---


**Claude**

One test fails. I'll check whether it also fails on `master`, and reflow the long README line.

---


**Claude**

That test fails without my changes too, so it's unrelated. I'll commit to the PR #7 branch.

---


**Claude**

`tenfold.py` now loads the Excel sheet from its new location, and the fix is pushed to PR #7: https://github.com/HAIM-LAB/context-pose/pull/7

**The fix** ([tenfold.py:53-54](src/asd_contextpose/tenfold.py#L53-L54)):
- **Path:** `SHEET` now points to `dataset/ASBD_plus_AAD_annotated_splited_10Fold_noHAction_v04.xlsx`.
- **Tab name:** the v04 file names its tab `ASBD_Plus_AAD_Plus_Youtube`, not `ASBD_Plus_AAD`, so changing the path alone would have failed. I added a `WORKSHEET` setting, and `load_sheet` now reads that tab.

**Check:** I loaded the sheet with the new code. It reads 190 clips: 152 across folds F1 to F10 and 38 in `test`, which matches the README.

**README:** the "Data layout" section said the sheet was inside `dataset/ASBD_Plus_AAD_10Fold`, so I changed it to give the new location.

**Tests:** lint passes and 188 of 189 tests pass. The one failure, `test_still_window_has_no_motion_and_is_sampled_uniformly` in `tests/test_motion_features.py`, fails on `master` without my changes too, so it isn't caused by this fix.

---


**User**

merge the PR

---


**Claude**

PR #7 is merged into `master`, so the Excel sheet is now on GitHub. It merged as a merge commit (`2aa345d`), the same way as the earlier PRs. GitHub showed no conflicts, and the repo has no automated checks to run.

`master` now has the sheet in `dataset/`, the README pointing to it, and `tenfold.py` reading it from there. Your local checkout is on `master` and up to date.

I left the `docs/annotation-sheet` and `docs/dataset-release` branches on GitHub, and you can delete both.

---
