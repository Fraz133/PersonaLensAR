# PersonaLensAR

Mixed Reality face recognition app for Meta Quest 3 that identifies people and overlays their LinkedIn profile as a 3D card in your field of view.

---

## Team

| Name | Reg No | Role |
|---|---|---|
| Ahmad Liaqat | BSCS23067 | Client Side — Meta Quest 3 |
| Mohsin Fawad | BSCS23161 | Client & Server Integration |
| M. Usama Naeem | BSCS23164 | Server & Deployment |
| Fraz Liaqat | BSCS23133 | Server & LinkedIn Crawling |
| Amam Shamil | BSCS23025 | Server & Database |

---

## Unity Version

**Unity 2022.3.62f1 (LTS)**

---

## How to Run

**Requirements:** Meta Quest 3, Wi-Fi connection, ADB installed

```bash
adb install PersonLens.apk
```

Launch the app from the headset library. Point at a person and press **A** to scan. A profile card appears in ~2 seconds anchored to their position.

> Make sure the headset is connected to Wi-Fi — internet is required for face recognition and profile enrichment.

---

## Folder Contents

```
PersonaLensGroup/
├── screenshots/                                     # Screenshots of running app on Meta Quest 3
├── Complete App Demo Video                          # Full demo recording from start to end
├── Complete Project Repo                            # Full project repository (or Drive link)
├── PersonaLens_BSCS23067_161_133_164_025.pptx      # Presentation slides
├── PersonaLensAR_Report                             # Written report (PDF)
├── PersonaLensPack                                  # Complete Unity package file
├── PersonLens.apk                                   # Installable APK (59 MB)
├── storyboard                                       # Scanned hand-drawn storyboard frames
└── README.md
```

---

## Notes

- Primary server is on HuggingFace Spaces — may have a cold-start delay of a few seconds if idle
- Built and tested on Meta Quest 3, OculusOS, Android API Level 32, ARM64
