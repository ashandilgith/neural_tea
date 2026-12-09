# Research notes

## Burden
- About 1.1 billion people have migraine, roughly 14–15% of the world's population (GBD).
- WHO Global Health Estimates 2021 rank migraine third among causes of disability-adjusted life years.
- It is the leading cause of lost healthy life-years in women of childbearing age; women carry about twice men's headache disability (GBD 2023: 740 vs 364 YLD per 100k).

## Science
- Migraine is a brain disorder involving the trigeminovascular system, brainstem, hypothalamus and thalamus; widened blood vessels alone don't explain it.
- CGRP is central: it rises during attacks, giving it can provoke attacks, and blocking it treats them (gepants, CGRP antibodies).
- Phases: prodrome (hours to 2 days before) → aura (in some people) → headache → postdrome. The hypothalamus becomes active before the pain starts.
- Threshold model: several factors (hormones, sleep, stress) stack up until an attack starts.

## Patient experience
- Burden between attacks: anxiety, avoidance and reluctance to make plans (Eurolight; MIBS-4).
- Stigma: 31.7% experience it often or very often (OVERCOME US), linked to more disability.
- Logging is hard during an attack: detailed forms take 1–2 minutes.
- Medication-overuse headache (ICHD-3): simple painkillers on 15 or more days a month, or triptans, opioids and combination painkillers on 10 or more, for over 3 months. Gepants are not expected to cause it.

## Triggers: evidence
- Most reported: stress, menstruation, sleep, missed meals, light, weather, alcohol.
- Many "triggers" (light, smells, food cravings) may be early prodrome symptoms rather than causes (Schulte 2015; Karsan/Goadsby 2021).
- Stress let-down: relaxing after high stress predicts attacks (Lipton 2014).
- Menstruation is the strongest single trigger; the premenstrual phase amplifies stress and short sleep.
- Weather: the evidence is mixed; at most a modest effect, mostly when combined with other factors.
- Real trigger analysis needs the days without attacks too, so daily check-ins are essential.

## Forecasting studies
- Stubberud 2023: 18 patients, diary plus wearable data; random forest performed best.
- Nerivio (2025–26): 53k users, 770k reports; XGBoost reached 91% precision and AUC 0.89; 30-day history was the main driver and early signs contributed about 11%.
- NorHead 2026: time-series models on biofeedback data reached AUC 0.84 (next day) and 0.76 (3 days ahead).

## Sources
- WHO headache fact sheet — https://www.who.int/news-room/fact-sheets/detail/headache-disorders
- GBD 2023 headache (Lancet Neurol, Dec 2025)
- CGRP and the trigeminal system — https://pmc.ncbi.nlm.nih.gov/articles/PMC6593989
- Premonitory symptoms vs triggers — https://pmc.ncbi.nlm.nih.gov/articles/PMC4385011 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC8068686
- Stress let-down — https://pmc.ncbi.nlm.nih.gov/articles/PMC4001194
- Sex differences in triggers — https://pmc.ncbi.nlm.nih.gov/articles/PMC8111230
- Interictal burden (Eurolight) — https://pmc.ncbi.nlm.nih.gov/articles/PMC4754227
- Stigma (OVERCOME) — https://pmc.ncbi.nlm.nih.gov/articles/PMC11097761
- Weather — https://pmc.ncbi.nlm.nih.gov/articles/PMC10940451 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC12617017
- Medication overuse — https://www.rightdecisions.scot.nhs.uk/neurology-pathways/headache/medication-overuse-guidance/
- Forecasting — https://pubmed.ncbi.nlm.nih.gov/37096352/ ; https://pubmed.ncbi.nlm.nih.gov/41913100/ ; https://www.medicalnewstoday.com/articles/ai-model-predicts-next-day-migraine-risk-91-precision-large-study
