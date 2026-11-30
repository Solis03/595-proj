# Team 3 final presentation (reveal.js)

- `index.html`: the deck (9 slides, ~5 min). Press `S` for speaker notes with timing and a suggested speaker split.
- `3-slides.pdf`: the upload file for the class drive (`ID-slides.pdf` naming).
- `3-slides.pptx`: the same deck on the UMich template, editable in PowerPoint/WPS (speaker notes included, plus a closing thank-you slide). `3-slides.pdf` above is still the reveal.js export; re-export it from this file if we present the PowerPoint version.

```sh
npm install            # reveal.js + playwright-core (uses your installed Chrome)
npm run pdf            # regenerates 3-slides.pdf
npm run serve          # optional: http://localhost:8000
```

Every number on the slides comes from `report/extension_generated/`, `report/scaling_generated/`, and `report/api_calm_generated.tex`.
