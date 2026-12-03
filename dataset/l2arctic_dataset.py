#!/usr/bin/env python3
"""
L2-ARCTIC / CMU-ARCTIC dataset builder.

Builds paired speech data from L2-ARCTIC (non-native accents) and CMU-ARCTIC (native standard).
Computes prompt intersection across all speakers and generates standardized experiment dataset JSON.
"""

import os
import re
import json
import librosa
import numpy as np
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Set
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# L2-ARCTIC speaker info: {speaker_id: (gender, native_language)}
L2_SPEAKER_INFO = {
    'ABA':   ('M', 'Arabic'),
    'SKA':   ('F', 'Arabic'),
    'YBAA':  ('M', 'Arabic'),
    'ZHAA':  ('F', 'Arabic'),
    'BWC':   ('M', 'Chinese'),
    'LXC':   ('F', 'Chinese'),
    'NCC':   ('F', 'Chinese'),
    'TXHC':  ('M', 'Chinese'),
    'ASI':   ('M', 'Hindi'),
    'RRBI':  ('M', 'Hindi'),
    'SVBI':  ('F', 'Hindi'),
    'TNI':   ('F', 'Hindi'),
    'HJK':   ('F', 'Korean'),
    'HKK':   ('M', 'Korean'),
    'YDCK':  ('F', 'Korean'),
    'YKWK':  ('M', 'Korean'),
    'EBVS':  ('M', 'Spanish'),
    'ERMS':  ('M', 'Spanish'),
    'MBMPS': ('F', 'Spanish'),
    'NJS':   ('F', 'Spanish'),
    'HQTV':  ('M', 'Vietnamese'),
    'PNV':   ('F', 'Vietnamese'),
    'THV':   ('F', 'Vietnamese'),
    'TLV':   ('M', 'Vietnamese'),
}

# CMU-ARCTIC speaker info: {dir_name: (speaker_id, gender)}
CMU_SPEAKER_INFO = {
    'cmu_us_bdl_arctic': ('bdl', 'M'),
    'cmu_us_clb_arctic': ('clb', 'F'),
    'cmu_us_rms_arctic': ('rms', 'M'),
    'cmu_us_slt_arctic': ('slt', 'F'),
}


class L2ArcticDatasetBuilder:
    """L2-ARCTIC + CMU-ARCTIC dataset builder."""

    def __init__(self, l2arctic_root: str, cmu_arctic_root: str,
                 target_sample_rate: int = 16000):
        self.l2arctic_root = Path(l2arctic_root)
        self.cmu_arctic_root = Path(cmu_arctic_root)
        self.target_sample_rate = target_sample_rate

        # Text source: PROMPTS file (shared across all speakers)
        self.prompts_file = self.l2arctic_root / 'PROMPTS'
        # prompt_id -> text mapping
        self.prompts: Dict[str, str] = {}

    # ─────────────────── Text Loading ───────────────────

    def load_prompts(self) -> Dict[str, str]:
        """
        Load all prompt texts from PROMPTS file.
        Format: ( arctic_a0001 "Author of the danger trail, Philip Steels, etc." )
        """
        if not self.prompts_file.exists():
            raise FileNotFoundError(f"PROMPTS file not found: {self.prompts_file}")

        with open(self.prompts_file, 'r') as f:
            for line in f:
                line = line.strip()
                m = re.match(r'\(\s*(arctic_\w+)\s+"(.+)"\s*\)', line)
                if m:
                    prompt_id, text = m.group(1), m.group(2)
                    self.prompts[prompt_id] = text

        logger.info(f"Loaded {len(self.prompts)} prompts from PROMPTS file")
        return self.prompts

    # ─────────────────── Scan wav files ───────────────────

    def _scan_l2_speaker(self, speaker_id: str) -> Set[str]:
        """Return set of prompt_ids that have wav for this L2 speaker."""
        wav_dir = self.l2arctic_root / speaker_id / 'wav'
        if not wav_dir.exists():
            return set()
        return {f.stem for f in wav_dir.glob('*.wav')}

    def _scan_cmu_speaker(self, dir_name: str) -> Set[str]:
        """Return set of prompt_ids that have wav for this CMU speaker."""
        wav_dir = self.cmu_arctic_root / dir_name / 'wav'
        if not wav_dir.exists():
            return set()
        return {f.stem for f in wav_dir.glob('*.wav')}

    def compute_prompt_intersection(self) -> Set[str]:
        """
        Compute the intersection of prompts available across all speakers (L2 + CMU).
        """
        all_sets: Dict[str, Set[str]] = {}

        # L2 speakers
        for speaker_id in L2_SPEAKER_INFO:
            prompts = self._scan_l2_speaker(speaker_id)
            if not prompts:
                logger.warning(f"L2 speaker {speaker_id} has no wav files, skipping")
                continue
            all_sets[speaker_id] = prompts

        # CMU speakers
        for dir_name in CMU_SPEAKER_INFO:
            prompts = self._scan_cmu_speaker(dir_name)
            speaker_id = CMU_SPEAKER_INFO[dir_name][0]
            if not prompts:
                logger.warning(f"CMU speaker {speaker_id} has no wav files, skipping")
                continue
            all_sets[f"cmu_{speaker_id}"] = prompts

        # Intersection
        intersection: Optional[Set[str]] = None
        for name, s in all_sets.items():
            logger.info(f"  {name:15s}: {len(s)} prompts")
            intersection = s.copy() if intersection is None else intersection & s

        # Also intersect with PROMPTS file (ensure text is available)
        prompts_ids = set(self.prompts.keys())
        intersection = intersection & prompts_ids if intersection else set()

        logger.info(f"Prompt intersection: {len(intersection)} (all {len(all_sets)} speakers + PROMPTS file)")
        return intersection

    # ─────────────────── Path Utils ───────────────────

    def _l2_wav_path(self, speaker_id: str, prompt_id: str) -> str:
        return str(self.l2arctic_root / speaker_id / 'wav' / f'{prompt_id}.wav')

    def _cmu_wav_path(self, dir_name: str, prompt_id: str) -> str:
        return str(self.cmu_arctic_root / dir_name / 'wav' / f'{prompt_id}.wav')

    # ─────────────────── Duration Utils ───────────────────

    @staticmethod
    def _get_duration(audio_path: str) -> float:
        try:
            return librosa.get_duration(path=audio_path)
        except Exception as e:
            logger.warning(f"Failed to get duration {audio_path}: {e}")
            return 0.0

    # ─────────────────── Build Dataset ───────────────────

    def build_dataset(self, output_path: str,
                      max_pairs_per_sentence: int = 1000,
                      duration_based_pairing: bool = True) -> Dict:
        """Build full experiment dataset."""
        # 1. Load text
        self.load_prompts()

        # 2. Compute prompt intersection
        valid_prompts = sorted(self.compute_prompt_intersection())
        logger.info(f"Using {len(valid_prompts)} valid prompts to build dataset")

        # 3. Build pairs for each prompt
        experiment_dataset = {
            'metadata': {
                'dataset_name': 'L2Arctic_Locate_Experiment',
                'creation_time': str(np.datetime64('now')),
                'num_sentences': len(valid_prompts),
                'target_sample_rate': self.target_sample_rate,
                'standard_accents': ['American English (CMU-ARCTIC)'],
                'target_accents': list(sorted(set(
                    lang for _, lang in L2_SPEAKER_INFO.values()
                ))),
                'num_standard_speakers': len(CMU_SPEAKER_INFO),
                'num_accent_speakers': len(L2_SPEAKER_INFO),
            },
            'sentences': {}
        }

        all_pairs_meta = []  # (pair_dict, duration_diff)

        for prompt_id in tqdm(valid_prompts, desc="Building pairs"):
            text = self.prompts[prompt_id]

            # Standard speakers (CMU)
            standard_speakers = []
            for dir_name, (spk_id, gender) in CMU_SPEAKER_INFO.items():
                wav_path = self._cmu_wav_path(dir_name, prompt_id)
                standard_speakers.append({
                    'speaker_id': spk_id,
                    'audio_path': wav_path,
                    'accent': 'American English',
                    'gender': gender,
                    'region': 'North America',
                })

            # Accent speakers (L2)
            accent_speakers = []
            for spk_id, (gender, lang) in L2_SPEAKER_INFO.items():
                wav_path = self._l2_wav_path(spk_id, prompt_id)
                accent_speakers.append({
                    'speaker_id': spk_id,
                    'audio_path': wav_path,
                    'accent': lang,
                    'gender': gender,
                    'region': lang,  # compatible with VCTK format
                })

            # Duration-based pairing
            if duration_based_pairing:
                # Get all durations
                std_durs = {s['speaker_id']: self._get_duration(s['audio_path'])
                            for s in standard_speakers}
                acc_durs = {s['speaker_id']: self._get_duration(s['audio_path'])
                            for s in accent_speakers}

                # All combinations + duration diff
                candidate_pairs = []
                for std in standard_speakers:
                    for acc in accent_speakers:
                        diff = abs(std_durs[std['speaker_id']] - acc_durs[acc['speaker_id']])
                        candidate_pairs.append((std, acc, diff))

                candidate_pairs.sort(key=lambda x: x[2])
                selected = candidate_pairs[:max_pairs_per_sentence]
            else:
                selected = [(std, acc, 0.0)
                            for std in standard_speakers
                            for acc in accent_speakers]

            # Build sentence data
            pairs_list = []
            for std, acc, diff in selected:
                pair = {
                    'pair_id': f"{prompt_id}_{std['speaker_id']}_vs_{acc['speaker_id']}",
                    'standard': std,
                    'accent': acc,
                    'contrast': f"American English vs {acc['accent']}",
                    'duration_diff': diff,
                }
                pairs_list.append(pair)
                all_pairs_meta.append((pair, diff))

            experiment_dataset['sentences'][prompt_id] = {
                'sentence_id': prompt_id,
                'text': text,
                'standard_speakers': standard_speakers,
                'accent_speakers': accent_speakers,
                'pairs': pairs_list,
            }

        # 4. Global sort by duration_diff
        all_pairs_meta.sort(key=lambda x: x[1])
        sorted_pair_ids = [p['pair_id'] for p, _ in all_pairs_meta]

        total_pairs = len(sorted_pair_ids)
        experiment_dataset['metadata']['total_pairs'] = total_pairs
        experiment_dataset['metadata']['pairing_strategy'] = (
            'duration_based' if duration_based_pairing else 'full_combination'
        )
        experiment_dataset['metadata']['max_pairs_per_sentence'] = max_pairs_per_sentence
        experiment_dataset['metadata']['globally_sorted_by_duration'] = True
        experiment_dataset['metadata']['sorted_pair_ids'] = sorted_pair_ids

        # Duration statistics
        all_diffs = [d for _, d in all_pairs_meta]
        if all_diffs:
            experiment_dataset['metadata']['duration_statistics_all'] = {
                'total_pairs': total_pairs,
                'mean_diff': float(np.mean(all_diffs)),
                'median_diff': float(np.median(all_diffs)),
                'max_diff': float(np.max(all_diffs)),
                'min_diff': float(np.min(all_diffs)),
                'p95_diff': float(np.percentile(all_diffs, 95)),
                'p99_diff': float(np.percentile(all_diffs, 99)),
            }
            top2000 = all_diffs[:min(2000, len(all_diffs))]
            experiment_dataset['metadata']['duration_statistics_top2000'] = {
                'total_pairs': len(top2000),
                'mean_diff': float(np.mean(top2000)),
                'median_diff': float(np.median(top2000)),
                'max_diff': float(np.max(top2000)),
                'min_diff': float(np.min(top2000)),
                'p95_diff': float(np.percentile(top2000, 95)),
                'p99_diff': float(np.percentile(top2000, 99)),
            }

        logger.info(f"Dataset built: {len(valid_prompts)} prompts, {total_pairs} pairs")

        # 5. Save
        logger.info(f"Saving to: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(experiment_dataset, f, ensure_ascii=False, indent=2)

        return experiment_dataset


def main():
    project_root = Path(__file__).resolve().parent.parent
    l2arctic_root = project_root / 'data' / 'l2arctic'
    cmu_arctic_root = project_root / 'data' / 'cmu_arctic'
    output_path = project_root / 'data' / 'l2arctic_locate_dataset.json'

    builder = L2ArcticDatasetBuilder(
        l2arctic_root=str(l2arctic_root),
        cmu_arctic_root=str(cmu_arctic_root),
        target_sample_rate=16000,
    )

    dataset = builder.build_dataset(
        output_path=str(output_path),
        max_pairs_per_sentence=1000,  # 4 CMU x 24 L2 = 96 pairs/prompt, well under 1000
        duration_based_pairing=True,
    )

    meta = dataset['metadata']
    print(f"\n{'='*60}")
    print(f"Dataset built successfully!")
    print(f"  Prompts: {meta['num_sentences']}")
    print(f"  Total pairs: {meta['total_pairs']}")
    print(f"  Standard speakers: {meta['num_standard_speakers']}")
    print(f"  Accent speakers: {meta['num_accent_speakers']}")
    if 'duration_statistics_all' in meta:
        ds = meta['duration_statistics_all']
        print(f"  Duration diff: mean={ds['mean_diff']:.3f}s, "
              f"median={ds['median_diff']:.3f}s, max={ds['max_diff']:.3f}s")
    print(f"  Output: {output_path}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
