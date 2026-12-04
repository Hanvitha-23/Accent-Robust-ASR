# Strict test set

The final evaluation union contains **3,762 L2-ARCTIC utterances**, 12 held-out speakers, and 33,120 reference words. The exact fold definitions are in `finetune/data/l2arctic_strict_aligned_splits.json`.

Public Google Drive link required for course submission:

**https://drive.google.com/drive/folders/1sCSaXTXN9Q_Iv2rWBhWkFzzXkqbiiunA?usp=sharing**

Raw L2-ARCTIC audio is not committed to GitHub. To construct the exact upload folder from a legal local copy of L2-ARCTIC:

```bash
python scripts/build_test_set_for_drive.py \
  --splits finetune/data/l2arctic_strict_aligned_splits.json \
  --dataset-root /path/to/l2arctic \
  --output /path/to/l2arctic_strict_test_3762
```

The command writes one copy of each audio file plus `metadata.csv`, `README.txt`, and `SHA256SUMS.txt`. Upload that folder to Google Drive, set access to **Anyone with the link / Viewer**, paste the URL above, and verify it in a private/incognito browser.

Redistribution must follow the L2-ARCTIC dataset terms and preserve its attribution/license files.

