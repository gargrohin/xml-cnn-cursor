# Data Acquisition Plan for XML-CNN Reproduction

## Problem Statement

We currently have **BOW TF-IDF features** for RCV1, but the paper explicitly states that XML-CNN requires **raw text documents** as input.

## Evidence from Paper

From Section 4.1 (Datasets):

> "The TF-IDF features and the class labels for all of these datasets are available in the Extreme Classification Repository. In our experiments, the non-deep learning methods (FastXML, SLEEC and PD-Sparse) used the vectors of TF-IDF features to represent input documents, **while the deep learning methods (FastText, Bow-CNN and CNN-Kim and XML-CNN) require raw text of documents as input, which we obtained from the authors of the repository**."

## What We Need

### For Each Dataset:
1. **Raw text documents** (not TF-IDF features)
2. **Label annotations** (we already have these)
3. **Train/test splits** (we already have these)

### Format Requirements (from paper):
- Raw text with words that have corresponding TF-IDF features
- Vocabulary should match the TF-IDF feature set (47,236 words for RCV1)
- Preprocessing: Remove words without TF-IDF features

## Options to Obtain Raw Text

### Option 1: Contact Repository Maintainers ⭐ (RECOMMENDED)
**Repository**: Extreme Classification Repository  
**URL**: https://manikvarma.github.io  
**Contact**: Look for contact information on the website

**What to request**:
- Raw text versions of datasets (RCV1, EUR-Lex, Amazon-12K, Wiki-30K, Amazon-670K, Wiki-500K)
- Preprocessing scripts used to prepare the text
- Any documentation about the text format

**Email Template**:
```
Subject: Request for Raw Text Datasets for XML-CNN Reproduction

Dear Professor Varma,

I am working on reproducing the results from the paper "Deep Learning for 
Extreme Multi-label Text Classification" (XML-CNN). I have successfully 
downloaded the TF-IDF features and labels from the Extreme Classification 
Repository, but I notice that the paper mentions the deep learning methods 
require raw text as input.

Could you please provide access to the raw text versions of the datasets, 
particularly:
- RCV1
- EUR-Lex  
- Amazon-12K
- Wiki-30K

Any preprocessing scripts or documentation would also be greatly appreciated.

Thank you for maintaining this valuable resource!

Best regards,
[Your Name]
```

---

### Option 2: Original RCV1-v2 Corpus
**Source**: Reuters Corpus Volume 1 (RCV1-v2)  
**Official**: NIST (National Institute of Standards and Technology)  
**URL**: https://trec.nist.gov/data/reuters/reuters.html

**Challenges**:
- May require license agreement
- Need to align with XC Repository's train/test split
- Need to filter to matching vocabulary (47,236 words)
- May have different label space (103 vs 2,456)

**Steps**:
1. Check if RCV1-v2 is freely available
2. Download corpus
3. Map documents to XC Repository IDs
4. Apply preprocessing to match TF-IDF vocabulary

---

### Option 3: Alternative Datasets with Public Text
Some datasets might have publicly available raw text:

#### Amazon Reviews
- **Original**: Amazon product reviews dataset
- **URL**: http://jmcauley.ucsd.edu/data/amazon/
- **Match**: Amazon-12K or Amazon-670K from XC Repository

#### Wikipedia
- **Original**: Wikipedia dumps
- **URL**: https://dumps.wikimedia.org/
- **Match**: Wiki-30K or Wiki-500K from XC Repository
- **Challenge**: Need to identify exact articles used

#### EUR-Lex
- **Original**: EUR-Lex legal documents
- **URL**: https://eur-lex.europa.eu/
- **Match**: EUR-Lex dataset from XC Repository

---

### Option 4: Check Paper Authors' Repository (if exists)
**Paper Authors**:
- Jingzhou Liu (Carnegie Mellon)
- Yuexin Wu (Carnegie Mellon)
- Wei-Cheng Chang (Carnegie Mellon)  
- Yiming Yang (Carnegie Mellon)

**Actions**:
1. Search for "XML-CNN" on GitHub
2. Check authors' GitHub profiles
3. Look for supplementary materials from SIGIR 2017

---

### Option 5: Reconstruct Text from BOW (LAST RESORT)
⚠️ **Not ideal** - This won't produce true raw text, but approximate sequences

**Approach**:
1. For each document's TF-IDF vector:
   - Get non-zero feature indices
   - Map indices to vocabulary words
   - Repeat words proportionally to TF-IDF weight
   - Shuffle to create pseudo-sequence
2. Results won't match true text, but might work

**Problems**:
- Loses word order completely
- Loses sentence structure
- Can't capture context
- Results won't match paper

---

## Immediate Next Steps

### Priority 1: Try to Find Existing Text Data
1. ✅ Check XC Repository website thoroughly for raw text downloads
2. ✅ Search for XML-CNN GitHub repository
3. ✅ Check SIGIR 2017 proceedings for supplementary materials
4. ⏳ Email repository maintainers

### Priority 2: Document Current Findings
1. ✅ Update PROJECT_LOG.md with this information
2. ✅ Create this plan document
3. ⏳ Wait for response from repository authors

### Priority 3: Prepare Alternative
1. ⏳ If no text available, consider starting with a different dataset
2. ⏳ Or focus on datasets where text is publicly available (e.g., Wikipedia)

---

## Decision Tree

```
Do we have raw text for RCV1?
├─ YES → Proceed with XML-CNN training
└─ NO
   ├─ Can we get it from repository authors?
   │  ├─ YES → Wait for response, then proceed
   │  └─ NO → Try Option 2 (RCV1-v2)
   │     ├─ SUCCESS → Map to XC splits
   │     └─ FAIL
   │        ├─ Try Option 3 (Alternative datasets)
   │        │  ├─ SUCCESS → Start with that dataset
   │        │  └─ FAIL → Last resort: reconstruct from BOW
   │        └─ OR: Focus on datasets with public text
```

---

## Current Status

- ✅ Downloaded BOW features for RCV1 (623,847 samples, 2,456 labels)
- ✅ Verified data loading works perfectly
- ✅ Implemented both text-based and BOW-based models
- ❌ Missing raw text data for proper reproduction
- ⏳ Need to contact repository authors

---

## Notes

### What We've Built So Far

Even though we don't have the right data yet, we've built:

1. **Complete implementation** of XML-CNN for text (`src/model.py`)
2. **Data preprocessing pipeline** for text (`src/data_utils.py`)
3. **Training pipeline** (`train.py`, `src/trainer.py`)
4. **Evaluation metrics** (`src/metrics.py`)
5. **BOW alternatives** (as learning exercise, but not for reproduction)

Once we obtain raw text data, we can immediately:
- Load it using our existing data loaders
- Train the model with our existing training scripts  
- Evaluate using our existing metrics
- Reproduce the paper's results

### Estimated Timeline

- **Best case** (raw text available from authors): 1-2 days
- **Medium case** (need to process RCV1-v2): 1-2 weeks
- **Worst case** (need alternative dataset): 2-4 weeks

---

**Created**: October 15, 2025  
**Last Updated**: October 15, 2025  
**Status**: Waiting for data acquisition strategy decision

