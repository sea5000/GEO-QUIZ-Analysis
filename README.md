# Geography-Quiz analysis

**Question:** do Americans or Europeans know each other's geography better?

**Answer (5 May 2025 pull, 121 responses):** in this sample, Americans know European geography far better than Europeans know U.S. geography. Americans got 13.9 of 20 European countries right on average; Europeans got 6.3 of 20 U.S. states right (Welch's t ≈ 7.3). Both groups scored well on their own region (Americans 18.0 of 20 on U.S. states, Europeans 17.2 of 20 on European countries).

This repo is the analysis half of the project. The survey itself is [Geography-Quiz](https://github.com/sea5000/Geography-Quiz), live at [quiz.spencer-anderson.com](https://quiz.spencer-anderson.com).

## What it does

- `firebase_Obj.py`: a `GeoPull` class that pulls responses from Firestore, normalizes them, and produces every output below.
- `geoPull_Script.py`: one-off data pull to a dated CSV.
- `main.py`: loads a dated pull and writes the maps and PCA outputs for that date.

Outputs per data pull (dated folders `4-4-25`, `11-4-25`, `24-4-25`, `5-5-25`):

- **Correctness maps**: share of correct answers per U.S. state and European country, split by respondent group (U.S., Europe, combined, Austria only).
- **PCA + k-means**: answers are standardized, reduced to two components, and clustered (k = 8) to show which places people get right or wrong together.
- CSV tables behind every map, so the figures can be checked.

## Run it

```bash
pip install firebase-admin pandas numpy matplotlib scikit-learn
python main.py          # rebuilds the 5-5-25 outputs from the committed CSV
```

`main.py` works from the committed CSV. Pulling fresh data (`geoPull_Script.py`) needs a Firebase service-account key, which is not in the repo.

## Limits

- **Convenience sample.** People chose to take the quiz, mostly through the authors' own networks. It doesn't represent either population.
- **"Europeans" is mostly Austrians**: 26 of 53 European respondents. Results say more about Austria than about Europe.
- Small groups: 55 Americans, 53 Europeans, 13 others or unstated.
- Each participant answered 20 random questions per region, so each state or country has few answers and per-place rates are noisy.

## Data

Responses were collected for a statistics course assignment ("Survey in Action").
