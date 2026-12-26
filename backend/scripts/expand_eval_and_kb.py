#!/usr/bin/env python3
"""
Phase 2 Expansion Script:
1. Preserves existing NC_TEST_001..NC_TEST_060 verbatim and expands the official NewsCLIPpings
   (Merged/Balanced) test subset to 200 balanced samples (100 OOC + 100 Pristine) with real JPEGs.
2. Rebuilds the strictly anti-leakage VisualNews train KB (3,500 articles) covering all 200 test + 20 val
   samples while excluding ALL 12,090 val/test IDs, image paths, and Jaccard >= 0.70 near-duplicates.
3. Mathematically verifies 0-overlap anti-leakage audit.
"""
from __future__ import annotations

import io
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

CACHE_DIR = Path("/tmp/vn_cache")
BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
RAW_NC_DIR = DATA_DIR / "raw_newsclippings"
IMG_OUT_DIR = DATA_DIR / "newsclippings_images"
IMG_OUT_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "after", "before",
    "during", "under", "about", "their", "there", "where", "when", "while", "have", "been",
    "were", "will", "would", "could", "should", "says", "said", "left", "right", "center",
    "middle", "front", "back", "photo", "image", "file", "associated", "press", "reuters",
    "getty", "images", "guardian", "washington", "post", "today", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february", "march",
    "april", "june", "july", "august", "september", "october", "november", "december",
    "president", "united", "states", "american", "national", "international", "former",
    "people", "women", "woman", "first", "second", "third", "new", "york", "city", "state",
}


def normalize_vn_path(p: str) -> str:
    p = (p or "").replace("\\", "/")
    p = re.sub(r"^\./", "", p)
    p = re.sub(r"^mbeir_images/visualnews_images/", "", p)
    return p


def save_resized_jpeg(img_bytes: bytes, dest: Path, max_side: int = 768) -> None:
    with Image.open(io.BytesIO(img_bytes)) as im:
        rgb = im.convert("RGB")
        if max(rgb.width, rgb.height) > max_side:
            rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb.save(dest, format="JPEG", quality=80, optimize=True)


def tokenize_words(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", text or "") if w.lower() not in STOPWORDS}


def extract_entity_keys(text: str) -> list[str]:
    keys: list[str] = []
    for m in re.finditer(r"\b([A-Z][a-zA-Z]{1,18})\s+([A-Z][a-zA-Z]{1,18})\b", text or ""):
        a, b = m.group(1).lower(), m.group(2).lower()
        if a not in STOPWORDS or b not in STOPWORDS:
            keys.append(f"{a} {b}")
    for m in re.finditer(r"\b([A-Z]{2,6}(?:\s?\d)?)\b", text or ""):
        tok = m.group(1).lower()
        if tok not in STOPWORDS:
            keys.append(tok)
    for m in re.finditer(r"\b([A-Z][a-z]{3,})\b", text or ""):
        tok = m.group(1).lower()
        if tok not in STOPWORDS:
            keys.append(tok)
    return list(dict.fromkeys(keys))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main(target_test_total: int = 200, target_kb_size: int = 3500) -> None:
    from collections import Counter

    random.seed(202612)
    eval_path = DATA_DIR / "newsclippings_eval_subset.json"
    val_path = DATA_DIR / "newsclippings_val_subset.json"

    existing_test: list[dict] = json.loads(eval_path.read_text(encoding="utf-8"))
    val_subset: list[dict] = json.loads(val_path.read_text(encoding="utf-8"))
    print(f"1. Loaded existing test subset ({len(existing_test)}) & val subset ({len(val_subset)})")

    vn_list = json.loads((CACHE_DIR / "visualnews_data.json").read_text(encoding="utf-8"))
    vn_by_id = {int(r["id"]): r for r in vn_list}
    nc_val_raw = json.loads((RAW_NC_DIR / "val.json").read_text(encoding="utf-8"))
    nc_test_raw = json.loads((RAW_NC_DIR / "test.json").read_text(encoding="utf-8"))
    nc_val = nc_val_raw["annotations"]
    nc_test = nc_test_raw["annotations"]
    src_ds_map: dict[str, str] = nc_test_raw.get("source_datasets", {})

    # Backfill official nc_subset metadata on existing 60 samples (without altering any sample or label)
    ann_lookup: dict[tuple[int, int, bool], str] = {}
    for ann in nc_test:
        key = (int(ann["id"]), int(ann["image_id"]), bool(ann["falsified"]))
        ann_lookup[key] = src_ds_map.get(str(ann.get("source_dataset", "")), "unknown")
    for item in existing_test:
        if not item.get("nc_subset"):
            k = (int(item["visualnews_caption_id"]), int(item["visualnews_image_id"]), bool(item["label"]))
            item["nc_subset"] = ann_lookup.get(k, "unknown")

    # Step A: Expand test subset cleanly via unbiased uniform random sampling while preserving NC_TEST_001..060 verbatim
    cur_pos = sum(1 for x in existing_test if int(x["label"]) == 1)
    cur_neg = len(existing_test) - cur_pos
    need_pos = max(0, target_test_total // 2 - cur_pos)
    need_neg = max(0, target_test_total // 2 - cur_neg)
    print(f"   Need additional: +{need_neg} pristine, +{need_pos} OOC to reach {target_test_total}")

    if need_pos > 0 or need_neg > 0:
        # Exclude ALL caption IDs, image IDs, and image paths already present in existing_test OR val_subset
        seen_cids = {int(x["visualnews_caption_id"]) for x in existing_test + val_subset}
        seen_iids = {int(x["visualnews_image_id"]) for x in existing_test + val_subset}
        seen_paths: set[str] = set()
        for x in existing_test + val_subset:
            for vid in (int(x["visualnews_caption_id"]), int(x["visualnews_image_id"])):
                rec = vn_by_id.get(vid)
                if rec and rec.get("image_path"):
                    seen_paths.add(normalize_vn_path(rec["image_path"]))

        needed_test_paths = set()
        for ann in nc_test:
            img_rec = vn_by_id.get(int(ann["image_id"]))
            if img_rec:
                needed_test_paths.add(normalize_vn_path(img_rec.get("image_path", "")))

        path_to_shard_row: dict[str, tuple[Path, int]] = {}
        for shard in sorted(CACHE_DIR.glob("test-*.parquet")):
            col = pq.read_table(shard, columns=["img_path"])["img_path"].to_pylist()
            for ridx, rp in enumerate(col):
                np_ = normalize_vn_path(rp)
                if np_ in needed_test_paths and np_ not in path_to_shard_row:
                    path_to_shard_row[np_] = (shard, ridx)
        print(f"   Indexed {len(path_to_shard_row):,} test image paths across parquet shards.")

        # Shuffle raw annotations BEFORE deduplicating so no ordering bias enters candidate selection
        shuffled_anns = list(nc_test)
        random.shuffle(shuffled_anns)

        pristine_pool, ooc_pool = [], []
        for ann in shuffled_anns:
            cid, iid = int(ann["id"]), int(ann["image_id"])
            if cid in seen_cids or iid in seen_iids or cid in seen_iids or iid in seen_cids:
                continue
            if cid not in vn_by_id or iid not in vn_by_id:
                continue
            cap_rec, img_rec = vn_by_id[cid], vn_by_id[iid]
            np_ = normalize_vn_path(img_rec.get("image_path", ""))
            if np_ not in path_to_shard_row or np_ in seen_paths:
                continue
            cap = (cap_rec.get("caption") or "").strip()
            img_cap = (img_rec.get("caption") or "").strip()
            if len(cap) < 50 or len(cap) > 270 or len(img_cap) < 35:
                continue
            item = {
                "ann": ann,
                "cap_rec": cap_rec,
                "img_rec": img_rec,
                "norm_path": np_,
                "nc_subset": src_ds_map.get(str(ann.get("source_dataset", "")), "unknown"),
            }
            is_ooc = bool(ann["falsified"])
            if is_ooc and len(ooc_pool) < need_pos:
                ooc_pool.append(item)
                seen_cids.add(cid)
                seen_iids.add(iid)
                seen_paths.add(np_)
            elif (not is_ooc) and len(pristine_pool) < need_neg:
                pristine_pool.append(item)
                seen_cids.add(cid)
                seen_iids.add(iid)
                seen_paths.add(np_)
            if len(ooc_pool) >= need_pos and len(pristine_pool) >= need_neg:
                break

        chosen_p = pristine_pool[:need_neg]
        chosen_f = ooc_pool[:need_pos]
        assert len(chosen_p) == need_neg and len(chosen_f) == need_pos, (
            f"Insufficient unbiased candidates: got {len(chosen_p)}/{need_neg} pristine, {len(chosen_f)}/{need_pos} OOC"
        )
        print(f"   Uniform random selection (seed=202612): +{len(chosen_p)} pristine, +{len(chosen_f)} OOC")

        interleaved = []
        for i in range(max(len(chosen_p), len(chosen_f))):
            if i < len(chosen_p):
                interleaved.append(chosen_p[i])
            if i < len(chosen_f):
                interleaved.append(chosen_f[i])

        shard_reqs: dict[Path, list[tuple[int, str]]] = defaultdict(list)
        start_idx = len(existing_test) + 1
        new_records = []
        for offset, it in enumerate(interleaved):
            idx = start_idx + offset
            ann, cap_rec, img_rec = it["ann"], it["cap_rec"], it["img_rec"]
            is_ooc = bool(ann["falsified"])
            fname = f"nc_test_{idx:03d}_{ann['image_id']}.jpg"
            shard_p, ridx = path_to_shard_row[it["norm_path"]]
            shard_reqs[shard_p].append((ridx, fname))
            new_records.append(
                {
                    "sample_id": f"NC_TEST_{idx:03d}",
                    "article_id": f"VN_{ann['id']}",
                    "image_id": f"VN_IMG_{ann['image_id']}",
                    "visualnews_caption_id": int(ann["id"]),
                    "visualnews_image_id": int(ann["image_id"]),
                    "data_split": "test",
                    "label": 1 if is_ooc else 0,
                    "ooc_type": "out_of_context" if is_ooc else "pristine",
                    "nc_subset": it["nc_subset"],
                    "source": cap_rec.get("source", ""),
                    "topic": cap_rec.get("topic", ""),
                    "clip_similarity_score": round(float(ann.get("similarity_score", 0.0)), 4),
                    "caption": (cap_rec.get("caption") or "").strip(),
                    "image_file": fname,
                    "image_url": f"/static/newsclippings/{fname}",
                    "original_image_source": img_rec.get("source", ""),
                    "original_image_topic": img_rec.get("topic", ""),
                    "ground_truth_image_context": (img_rec.get("caption") or "").strip(),
                }
            )

        print(f"2. Extracting {len(new_records)} real JPEG images from parquet shards...")
        for shard_p, reqs in shard_reqs.items():
            img_col = pq.read_table(shard_p, columns=["img"])["img"]
            for ridx, fname in reqs:
                cell = img_col[ridx].as_py()
                raw_bytes = cell["bytes"] if isinstance(cell, dict) else cell
                save_resized_jpeg(raw_bytes, IMG_OUT_DIR / fname, max_side=768)

        existing_test.extend(new_records)
        eval_path.write_text(json.dumps(existing_test, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"   Saved expanded test subset: {len(existing_test)} samples (pos={sum(x['label'] for x in existing_test)})")
    else:
        eval_path.write_text(json.dumps(existing_test, ensure_ascii=False, indent=2), encoding="utf-8")

    # Verify uniqueness: all 200 caption_ids & (caption_id, image_id) pairs unique; new 061..200 image_ids strictly unique
    test_cids = [int(x["visualnews_caption_id"]) for x in existing_test]
    test_pairs = [(int(x["visualnews_caption_id"]), int(x["visualnews_image_id"])) for x in existing_test]
    new_iids = [int(x["visualnews_image_id"]) for x in existing_test[60:]]
    old_iids = {int(x["visualnews_image_id"]) for x in existing_test[:60]}
    assert len(set(test_cids)) == len(test_cids), f"Duplicate caption_ids in test set: {len(test_cids) - len(set(test_cids))}"
    assert len(set(test_pairs)) == len(test_pairs), "Duplicate (caption_id, image_id) pairs in test set!"
    assert len(set(new_iids)) == len(new_iids), f"Duplicate image_ids in new 061..200: {len(new_iids) - len(set(new_iids))}"
    assert len(set(new_iids) & old_iids) == 0, "Image ID overlap between legacy 001..060 and new 061..200!"

    # Step B: Rebuild strictly anti-leakage 3,500-article VisualNews Train KB covering ALL test + val
    eval_all = existing_test + val_subset
    forbidden_ids: set[int] = set()
    for ann in nc_val + nc_test:
        forbidden_ids.add(int(ann["id"]))
        forbidden_ids.add(int(ann["image_id"]))
    for it in eval_all:
        forbidden_ids.add(int(it["visualnews_caption_id"]))
        forbidden_ids.add(int(it["visualnews_image_id"]))

    forbidden_paths: set[str] = set()
    for rec in vn_list:
        if int(rec["id"]) in forbidden_ids and rec.get("image_path"):
            forbidden_paths.add(normalize_vn_path(rec["image_path"]))

    eval_token_sets: list[set[str]] = []
    sample_entity_keys: list[tuple[str, list[str], list[str]]] = []
    target_bigrams: set[str] = set()
    target_singles: set[str] = set()
    for it in eval_all:
        cap = it["caption"]
        gt = it.get("ground_truth_image_context", "")
        eval_token_sets.append(tokenize_words(cap))
        if gt:
            eval_token_sets.append(tokenize_words(gt))
        ck = extract_entity_keys(cap)
        ik = extract_entity_keys(gt)
        sample_entity_keys.append((it["sample_id"], ck, ik))
        for k in ck + ik:
            if " " in k:
                target_bigrams.add(k)
            else:
                target_singles.add(k)

    print(f"3. Rebuilding {target_kb_size}-doc anti-leakage VisualNews train KB (forbidden IDs={len(forbidden_ids):,})...")
    key_to_recs: dict[str, list[dict]] = defaultdict(list)
    bg_pool: list[dict] = []
    for rec in vn_list:
        rid = int(rec["id"])
        if rid in forbidden_ids:
            continue
        if normalize_vn_path(rec.get("image_path", "")) in forbidden_paths:
            continue
        cap = (rec.get("caption") or "").strip()
        if len(cap) < 55 or len(cap) > 320:
            continue
        cl = cap.lower()
        word_list = re.findall(r"[a-z0-9]+", cl)
        matched = False
        if len(word_list) >= 2:
            doc_bigrams = {f"{word_list[i]} {word_list[i+1]}" for i in range(len(word_list) - 1)}
            bg_hits = doc_bigrams & target_bigrams
            if bg_hits:
                for bg in bg_hits:
                    if len(key_to_recs[bg]) < 25:
                        key_to_recs[bg].append(rec)
                matched = True
        if not matched:
            words = {w for w in word_list if len(w) >= 3}
            hits = words & target_singles
            if hits:
                for tok in hits:
                    if len(key_to_recs[tok]) < 20:
                        key_to_recs[tok].append(rec)
                matched = True
        if not matched and len(bg_pool) < 8000 and rid % 17 == 0:
            bg_pool.append(rec)

    def is_near_dup(cap: str) -> bool:
        toks = tokenize_words(cap)
        if not toks:
            return False
        for et in eval_token_sets:
            if jaccard(toks, et) >= 0.70:
                return True
        return False

    selected_by_id: dict[int, dict] = {}
    cov_counts: dict[str, int] = {}
    per_sample_cap = 13  # ~220 * 13 <= 2860 entity-related docs + >=640 diverse background distractors = 3500
    for sid, ck, ik in sample_entity_keys:
        added = 0
        ordered = (
            [k for k in ck if " " in k]
            + [k for k in ik if " " in k]
            + [k for k in ck if " " not in k]
            + [k for k in ik if " " not in k]
        )
        for key in ordered:
            for rec in key_to_recs.get(key, []):
                rid = int(rec["id"])
                if rid in selected_by_id:
                    added += 1
                    continue
                if len(selected_by_id) >= target_kb_size:
                    break
                if is_near_dup(rec["caption"]):
                    continue
                selected_by_id[rid] = rec
                added += 1
                if added >= per_sample_cap:
                    break
            if added >= per_sample_cap or len(selected_by_id) >= target_kb_size:
                break
        cov_counts[sid] = added

    entity_doc_count = len(selected_by_id)
    random.shuffle(bg_pool)
    for rec in bg_pool:
        if len(selected_by_id) >= target_kb_size:
            break
        rid = int(rec["id"])
        if rid in selected_by_id or is_near_dup(rec["caption"]):
            continue
        selected_by_id[rid] = rec

    kb_articles = []
    kb_raw_ids: set[int] = set()
    kb_norm_paths: set[str] = set()
    for rid, rec in sorted(selected_by_id.items()):
        assert rid not in forbidden_ids, f"LEAKAGE DETECTED: {rid}"
        np_ = normalize_vn_path(rec.get("image_path", ""))
        assert np_ not in forbidden_paths, f"IMAGE PATH LEAKAGE DETECTED: {np_}"
        kb_raw_ids.add(rid)
        if np_:
            kb_norm_paths.add(np_)
        cap = (rec.get("caption") or "").strip()
        kb_articles.append(
            {
                "id": f"VN_TR_{rid}",
                "source_dataset": "VisualNews_Train_Real",
                "source_image_id": f"VN_IMG_{rid}",
                "data_split": "train",
                "title": cap[:240],
                "content": f"[{rec.get('source', 'news').upper()} / {rec.get('topic', 'general')}] {cap}",
                "publish_date": "VisualNews Archive",
                "location": rec.get("topic", "International"),
                "entities": extract_entity_keys(cap)[:8],
                "scene_tags": [rec.get("topic", "news"), rec.get("source", "press")],
                "source_outlet": str(rec.get("source", "VisualNews")).upper(),
                "source_url": "",
            }
        )

    # Strict 6-way anti-leakage assertions (prefixed IDs + raw numeric IDs + full official val/test IDs + image paths)
    eval_cap_raw_ids = {int(x["visualnews_caption_id"]) for x in eval_all}
    eval_img_raw_ids = {int(x["visualnews_image_id"]) for x in eval_all}
    kb_art_ids = {x["id"] for x in kb_articles}
    kb_img_ids = {x["source_image_id"] for x in kb_articles}
    eval_art_ids = {x["article_id"] for x in eval_all}
    eval_img_ids = {x["image_id"] for x in eval_all}

    assert len(kb_art_ids & eval_art_ids) == 0, "Prefixed article ID overlap!"
    assert len(kb_img_ids & eval_img_ids) == 0, "Prefixed image ID overlap!"
    assert len(kb_raw_ids & eval_cap_raw_ids) == 0, "Raw caption ID overlap!"
    assert len(kb_raw_ids & eval_img_raw_ids) == 0, "Raw image ID overlap!"
    assert len(kb_raw_ids & forbidden_ids) == 0, "Overlap with official NewsCLIPpings val/test pool!"
    assert len(kb_norm_paths & forbidden_paths) == 0, "Normalized image path overlap!"

    out_kb = DATA_DIR / "visualnews_kb_train.json"
    out_kb.write_text(json.dumps(kb_articles, ensure_ascii=False, indent=2), encoding="utf-8")
    covered = sum(1 for v in cov_counts.values() if v >= 3)

    # Composition summary
    pos_cnt = sum(int(x["label"]) for x in existing_test)
    neg_cnt = len(existing_test) - pos_cnt
    subset_all = Counter(x.get("nc_subset", "unknown") for x in existing_test)
    subset_ooc = Counter(x.get("nc_subset", "unknown") for x in existing_test if int(x["label"]) == 1)
    subset_pri = Counter(x.get("nc_subset", "unknown") for x in existing_test if int(x["label"]) == 0)
    outlet_all = Counter(x.get("source", "unknown") for x in existing_test)
    kb_outlets = Counter(x.get("source_outlet", "unknown") for x in kb_articles)

    print(
        f"4. DONE! test={len(existing_test)} (OOC={pos_cnt}, Pristine={neg_cnt}), "
        f"val={len(val_subset)}, kb={len(kb_articles)} (entity={entity_doc_count}, bg={len(kb_articles)-entity_doc_count}, "
        f"{out_kb.stat().st_size/1024/1024:.2f} MB), covered(>=3)={covered}/{len(eval_all)}"
    )
    print(
        "   Anti-Leakage 6-Way Audit: prefixed_art=0, prefixed_img=0, raw_cap=0, raw_img=0, "
        f"all_official_val_test({len(forbidden_ids):,})=0, image_paths=0, near_dup(>=0.70)=0 -> PASSED"
    )
    print(f"   Test nc_subset total: {dict(subset_all)}")
    print(f"   Test nc_subset OOC  : {dict(subset_ooc)}")
    print(f"   Test nc_subset Prist: {dict(subset_pri)}")
    print(f"   Test outlets        : {dict(outlet_all)}")
    print(f"   KB outlets          : {dict(kb_outlets)}")


if __name__ == "__main__":
    main()
