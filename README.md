# Geography-Quiz analysis

**Question:** do Americans or Europeans know each other's geography better?

**Answer (5 May 2025 pull, 121 responses):** in this sample, Americans know European geography far better than Europeans know U.S. geography: on average 13.9 of 20 European countries right, against Europeans' 6.3 of 20 U.S. states (Welch's t ≈ 7.3). Both did well on their own region (Americans 18.0 of 20, Europeans 17.2 of 20).

This repo is the analysis half. The survey is [Geography-Quiz](https://github.com/sea5000/Geography-Quiz), live at [quiz.spencer-anderson.com](https://quiz.spencer-anderson.com).

## What it does

- `firebase_Obj.py`: `GeoPull` class that pulls and normalizes Firestore responses and produces every output below.
- `geoPull_Script.py`: one-off data pull to a dated CSV.
- `main.py`: writes the maps and PCA outputs for a dated pull.

Outputs per data pull (dated folders `4-4-25`, `11-4-25`, `24-4-25`, `5-5-25`):

- **Correctness maps**: share of correct answers per U.S. state and European country, split by respondent group (U.S., Europe, combined, Austria only).
- **PCA + k-means**: answers standardized, reduced to two components and clustered (k = 8), showing which places people get right or wrong together.
- The CSV tables behind every map.

## Run it

```bash
pip install firebase-admin pandas numpy matplotlib scikit-learn
python main.py          # rebuilds the 5-5-25 outputs from the committed CSV
```

Pulling fresh data (`geoPull_Script.py`) needs a Firebase service-account key, which isn't in the repo.

## Limits

- **Convenience sample.** Respondents opted in, so it represents neither population.
- **"Europeans" is mostly Austrians** (26 of 53), so the results say more about Austria than Europe.
- Small groups: 55 Americans, 53 Europeans, 13 others or unstated.
- Each person got 20 random places per region, so per-place rates rest on few answers and are noisy.
- **The PCA holds little.** Right answers dominate the counts, so two components keep only about 8% of the variation. On wrong answers only it's 22% (Europe) and 27% (U.S.), still a minority, since most places were mixed up with just one or two neighbors. The [portfolio page](https://about.spencer-anderson.com/projects/geo-quiz.html) shows both that PCA and a map of which places got confused.

## Data

Responses were collected for a statistics course assignment ("Survey in Action").
