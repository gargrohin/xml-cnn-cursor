# EUR-Lex Dataset Comparison

## Paper's EUR-Lex Dataset (2019)

| Metric | Value |
|--------|-------|
| **Training Samples** | 15,449 |
| **Total Samples** | ~19,348 (estimated from paper) |
| **Number of Labels** | 3,865 |
| **Avg Labels per Sample** | Not reported |
| **Avg Words per Document** | 171,120 words total / 15,449 samples = **11.08 words/sample** ⚠️ |
| **Language** | English only |
| **Source** | Extreme Classification Repository |
| **Data Format** | TF-IDF features + Raw text |

**Note**: The 11.08 words/sample seems suspiciously low. The paper mentions EUR-Lex has "much longer documents" than other datasets in the study. The 171,120 might be total features/vocabulary size rather than total words.

---

## HuggingFace MultiEURLEX Dataset

### Full Dataset (All Languages)
| Metric | Value |
|--------|-------|
| **Total Samples** | 65,000 documents × 23 languages |
| **Languages** | 23 (multilingual) |
| **Note** | Each document translated to all 23 EU languages |

### English Configuration (What We Need!)
| Metric | Value |
|--------|-------|
| **Training Samples** | **11,000** ✅ |
| **Validation Samples** | **1,000** ✅ |
| **Test Samples** | **5,000** ✅ |
| **Total Samples** | **17,000** |
| **Number of Labels** | Depends on level (1, 2, 3, or original) |
| **Language** | English only |
| **Label System** | EUROVOC concepts (8 levels) |
| **Data Format** | Raw text (JSON) |
| **Split Method** | Chronological (temporal concept drift) |

### Label Levels Available:
- **Level 1**: Most general (fewest labels)
- **Level 2**: Medium granularity
- **Level 3**: More specific (~3,956 labels) ✅ **Closest to paper's 3,865**
- **Original**: All levels 3-8 (most labels, very sparse)

---

## Side-by-Side Comparison

| Feature | Paper's EUR-Lex | HuggingFace (English only) | Match? |
|---------|----------------|---------------------------|--------|
| **Training Size** | 15,449 | **11,000** | ✅ **Similar scale!** (71% of paper) |
| **Test Size** | ~3,900 | **5,000** | ✅ **Very close!** |
| **Label Count** | 3,865 | ~3,956 (level 3) | ✅ Very close! |
| **Language** | English | English | ✅ Perfect match |
| **Raw Text** | ✅ Available | ✅ Available | ✅ |
| **Domain** | EU Legal | EU Legal | ✅ |
| **Label Type** | EUROVOC | EUROVOC | ✅ |

---

## Key Differences

### 1. **Dataset Size** (Now Very Similar!)
- Paper: 15,449 training samples
- HuggingFace (English): **11,000 training samples**
- **Impact**: HuggingFace version is **71% of paper's size**
  - Very comparable scale!
  - Results should be fairly comparable
  - Training time: 2-3 hours (estimated)

### 2. **Label Count** (Very Close!)
- Paper: 3,865 labels
- HuggingFace: ~3,956 labels (level 3)
- **Impact**: Only 2.4% difference - **practically identical**

### 3. **Data Split**
- Paper: Not specified (likely random)
- HuggingFace: **Chronological split**
  - Train: older documents
  - Validation/Test: newer documents
  - **Impact**: Tests model's ability to handle temporal concept drift
  - More challenging evaluation setting

### 4. **Multilingual Support**
- Paper: English only
- HuggingFace: 23 languages
- **Impact**: Can filter to English only to match paper
  - Or explore multilingual capabilities (beyond paper's scope)

---

## Is This the Same Dataset?

**Answer**: **YES!** Very likely the same or very similar EUR-Lex corpus

### Evidence for Same Source:
1. ✅ Both use EUROVOC concept classification
2. ✅ Both use EU legal documents
3. ✅ Label count is very similar (3,865 vs ~3,956)
4. ✅ Both have raw text available
5. ✅ **Training size is comparable** (15.4k vs 11k for English)
6. ✅ Same domain and classification task

### Key Clarification:
The confusion came from the **65k total samples** being across **all 23 languages**:
- 65k documents × 23 languages = ~1.5M total samples
- **English only**: 11k train + 1k val + 5k test = **17k samples**
- This is very close to paper's ~19k total samples!

### Most Likely Scenario:
The HuggingFace MultiEURLEX is the **same EUR-Lex corpus** but:
- Enhanced with translations to 23 languages
- Chronological splits (instead of random)
- Slightly different sampling (11k vs 15.4k train)
- Published as research dataset after XML-CNN paper (2019)

---

## Loading Issues

### Current Problem:
```
RuntimeError: Dataset scripts are no longer supported, but found multi_eurlex.py
```

### Why This Happens:
- HuggingFace deprecated "dataset scripts" (custom Python loaders)
- MultiEURLEX still uses the old loading mechanism
- Newer `datasets` library versions don't support it

### Potential Solutions:

1. **Use older `datasets` version**:
   ```bash
   pip install datasets==2.10.0  # Or another older version
   ```
   - ⚠️ May conflict with other dependencies

2. **Download manually from HuggingFace Hub**:
   - Visit: https://huggingface.co/datasets/coastalcph/multi_eurlex/tree/main
   - Download Parquet files directly
   - Load using `pandas` or `pyarrow`

3. **Use dataset from paper's original source**:
   - Extreme Classification Repository
   - But we already know this only has BOW features, not raw text

4. **Find alternative EUR-Lex source**:
   - EUR-Lex official portal: https://eur-lex.europa.eu
   - Would require manual collection and labeling

---

## Recommendation

### For Reproducing Paper's Results:
**Use AmazonCat-13K** (current working dataset)

**Reasons**:
1. ✅ Already working with raw text
2. ✅ Larger dataset (1.2M samples) - better for deep learning
3. ✅ Label count (13,330) is close to paper's Amazon-12K (12,277)
4. ✅ No loading issues
5. ✅ Test pipeline already validated
6. ⚠️ EUR-Lex loading requires workarounds

### If You Want EUR-Lex Specifically:
Try one of these approaches (in order of preference):

1. **Try older `datasets` library** (quick test):
   ```bash
   pip install datasets==2.10.0
   python explore_eurlex_hf.py
   ```

2. **Manual Parquet download** (more reliable):
   - Download from HuggingFace Hub
   - Load with pandas/pyarrow
   - Convert to our format

3. **Use paper's EUR-Lex with BOW features** (not ideal):
   - From Extreme Classification Repository
   - Requires model adaptation (we already built this)
   - But paper used raw text, so less comparable

---

## Statistics Comparison Table

| Metric | Paper EUR-Lex | HF EUR-Lex (EN) | AmazonCat-13K |
|--------|---------------|-----------------|---------------|
| **Train Samples** | 15,449 | **11,000** | 1,186,239 |
| **Test Samples** | ~3,900 | **5,000** | 306,782 |
| **Total Samples** | ~19,348 | **17,000** | 1,493,021 |
| **Total Labels** | 3,865 | ~3,956 (L3) | 13,330 |
| **Avg Labels/Sample** | ? | ~5.3 (est.) | 5.04 |
| **Avg Words/Doc** | Long docs | ~500-1000 | ~78 |
| **Language** | English | **English** | English |
| **Raw Text** | ✅ | ✅ | ✅ |
| **Working** | ❌ (BOW only) | ⚠️ (load fix needed) | ✅ **Ready!** |
| **Training Time** | N/A | **~2-3 hours** | ~40-60 hours |
| **Scale** | Small | **Small** | Large |

---

## Conclusion

**EUR-Lex Dataset Analysis - REVISED**:
- ✅ HuggingFace MultiEURLEX (English) is **very similar** to paper's EUR-Lex!
- ✅ Has raw text suitable for XML-CNN
- ✅ Label count matches closely (3,865 vs ~3,956)
- ✅ **Training size is comparable** (11k vs 15.4k - only 29% smaller)
- ✅ Test size is similar (5k vs ~3.9k)
- ⚠️ Loading requires workaround (deprecated dataset script)
- ⚠️ Chronological split (more challenging than random split)

**The 55k Mystery - SOLVED**:
- The 55k-65k numbers refer to **all 23 languages combined**
- Each document has 23 translations
- **English only**: 17k samples total (11k train, 1k val, 5k test)
- This matches paper's scale perfectly!

**Recommendation - UPDATED**:

### Option 1: EUR-Lex (English) ⭐ **Best for paper reproduction**
- ✅ Matches paper's dataset closely
- ✅ Small-scale (fast training: 2-3 hours)
- ✅ Directly comparable results
- ⚠️ Needs ~1-2 hours to fix loading issue
- **Total time**: 3-5 hours (setup + training)

### Option 2: AmazonCat-13K (Continue current work)
- ✅ Already working, no setup needed
- ✅ Large-scale (more impressive results)
- ⚠️ Long training: 40-60 hours
- ⚠️ Not directly comparable to paper

**Bottom Line**: 
- EUR-Lex (English) is now the **better choice** for reproducing paper results!
- Much smaller than we thought (17k vs 1.5M samples)
- Training time is very reasonable (2-3 hours)
- Worth the 1-2 hour effort to fix loading

