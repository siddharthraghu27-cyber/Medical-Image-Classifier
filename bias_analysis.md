# Skin Tone Bias Analysis: Why and How

## Why Models Perform Worse on Darker Skin Tones

### 1. Dataset Imbalance (Root Cause)

HAM10000 was collected primarily from European dermatology clinics. Estimated skin tone distribution:
- Fitzpatrick I-II (light): ~75-80% of images
- Fitzpatrick III-IV (medium): ~15-20%
- Fitzpatrick V-VI (dark): ~3-5%

When a model trains on this distribution, it learns features that are implicitly tuned for lighter skin. 
The model sees melanoma thousands of times on light skin but only dozens of times on dark skin — 
so it generalizes poorly to the latter.

### 2. Feature Entanglement

Neural networks learn correlated features. Skin tone (color, texture) is visually correlated with:
- Lesion appearance and contrast
- Background skin color
- Image exposure and white balance

If the model learns that "melanoma looks X on light skin," it may fail on dark skin where 
the contrast patterns and color presentation are different.

### 3. ITA-based Tone Estimation Limitations

We use Individual Typology Angle (ITA) computed from corner pixels to estimate skin tone 
rather than explicit Fitzpatrick labels. This approach:
- Works well for clear dermoscopy images with visible surrounding skin
- May be inaccurate for tightly-cropped images or low-light images
- Does not account for phototype vs. constitutive skin color distinction

### 4. Melanoma Presentation Differences

Melanoma in darker-skinned individuals:
- More common on acral (palm/sole) sites vs. sun-exposed areas
- Often amelanotic (lacks dark pigment) — appears pink/reddish
- HAM10000 does not include acral lentiginous melanoma well
- Less contrast with surrounding skin makes lesion detection harder

---

## Bias Metrics Explained

| Metric | Description | Fairness Implication |
|--------|-------------|----------------------|
| Melanoma Sensitivity | True positive rate for melanoma | Low = dangerous underdiagnosis |
| Balanced Accuracy | Mean recall across classes | Low = poor generalization |
| Macro AUC-ROC | Discrimination ability | Low = unreliable predictions |
| Equal Opportunity Gap | Sensitivity difference between groups | >5% = significant bias |
| Equity-Scaled AUC (ES-AUC) | AUC penalized by cross-group variance | Higher = more equitable |

**Critical threshold:** A sensitivity gap >0.10 (10%) between skin tone groups is clinically significant — 
it means a patient with dark skin is substantially more likely to have their melanoma missed.

---

## Mitigation Strategies Applied

### Strategy 1: Skin Tone Oversampling (Primary)
**What:** Use `WeightedRandomSampler` with higher weights for dark/medium skin tone samples.  
**Why it works:** Increases gradient signal from underrepresented groups, forcing the model to 
learn better features for those presentations.  
**Risk:** Can reduce overall accuracy if overweighting too aggressively. Use multipliers ≤ 4x.

### Strategy 2: Focal Loss
**What:** Down-weights easy (well-classified) examples, focuses on hard ones.  
**Why it works:** Melanoma on dark skin is "hard" — focal loss naturally gives it more weight.  
**Code:** See `training/loss.py → FocalLoss`

### Strategy 3: Post-hoc Threshold Calibration
**What:** Use a lower decision threshold for melanoma in darker skin tone groups.  
**Why it works:** Equalizes sensitivity across groups without retraining.  
**Tradeoff:** Increases false positive rate for dark skin group. Acceptable for screening.  
**Code:** See `mitigation/reweight.py → calibrate_thresholds()`

### Strategy 4: Gradient Reversal (Adversarial Debiasing)
**What:** Add a skin tone prediction head with reversed gradients. The backbone is penalized 
for encoding skin tone information.  
**Why it works:** Forces feature extractor to learn diagnosis-relevant features that are 
invariant to skin tone — the ideal behavior.  
**Code:** See `mitigation/reweight.py → SkinToneDiscriminator`  
**Note:** Requires skin tone group labels during training.

### Strategy 5: Cross-group Mixup
**What:** Data augmentation that blends images from different skin tone groups.  
**Why it works:** Creates synthetic "intermediate" presentations, smoothing the distribution.  
**Code:** See `mitigation/reweight.py → mixup_batch()`

---

## What Still Needs Work (Future Directions)

1. **Fitzpatrick17k integration**: A dedicated darker-skin dermatology dataset. Adding it as 
   auxiliary training data would provide real dark-skin examples, not just reweighted ones.

2. **Acral lentiginous melanoma**: HAM10000 lacks this subtype. A truly unbiased system needs 
   data from cancer registries that track melanoma in Black/Hispanic patients.

3. **Clinician-validated Fitzpatrick labels**: ITA estimation is a proxy. Ground truth labels 
   would improve fairness evaluation accuracy.

4. **Intersectionality**: Bias interacts with age, sex, and lesion site. A full audit should 
   stratify across multiple demographic dimensions simultaneously.

5. **Deployment monitoring**: Real-world performance monitoring with demographic tracking to 
   catch distributional shift from deployment populations.

---

## References

- Groh et al. (2021). Evaluating Deep Neural Networks Trained on Clinical Images in Dermatology 
  with the Fitzpatrick 17k Dataset.
- Daneshjou et al. (2022). Disparities in Dermatology AI Performance on a Diverse, Curated 
  Clinical Image Set. Science Advances.
- Tschandl et al. (2018). The HAM10000 dataset. Scientific Data.
- du Plessis & Schulz (2019). Individual Typology Angle and skin phototype.
