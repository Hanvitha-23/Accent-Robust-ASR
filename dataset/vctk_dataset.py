#!/usr/bin/env python3
"""
VCTK dataset builder.

Builds paired speech data from VCTK for multi-accent locate experiments.
Supports max_speakers_per_group to limit speakers per group (e.g. 4v4 mode).
"""

import os
import json
import glob
import librosa
import numpy as np
try:
    import torch
except ImportError:  # Dataset JSON construction does not require PyTorch.
    torch = None
from pathlib import Path
from collections import defaultdict, Counter
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Set
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class SpeakerInfo:
    """Speaker info."""
    speaker_id: str
    age: str
    gender: str
    accent: str
    region: str

@dataclass
class AudioSample:
    """Audio sample."""
    speaker_id: str
    sentence_id: str
    text: str
    audio_path: str
    speaker_info: SpeakerInfo


# Target accents
TARGET_ACCENTS = ['Scottish', 'SouthAfrican', 'American', 'Irish', 'Canadian', 'NorthernIrish']


class VCTKDatasetBuilder:
    """VCTK dataset builder (multi-accent)."""

    def __init__(self, vctk_root: str, target_sample_rate: int = 16000, cache_audio: bool = False):
        self.vctk_root = Path(vctk_root)
        self.target_sample_rate = target_sample_rate
        self.cache_audio = cache_audio

        if self.cache_audio and torch is None:
            raise RuntimeError("cache_audio=True requires PyTorch; use cache_audio=False to build JSON only")

        self.txt_dir = self.vctk_root / "txt"
        self.wav_dir = self.vctk_root / "wav48_silence_trimmed"
        self.speaker_info_file = self.vctk_root / "speaker-info.txt"

        if self.cache_audio:
            project_root = self.vctk_root.parent
            self.audio_cache_dir = project_root / ".cache" / "vctk_audio_features"
            self.audio_cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Audio features cached to: {self.audio_cache_dir}")

        self.speakers: Dict[str, SpeakerInfo] = {}
        self.samples: List[AudioSample] = []

        self.standard_accents = ['English']
        self.target_accents = TARGET_ACCENTS

        logger.info(f"Initializing VCTK dataset builder: {vctk_root}")
        logger.info(f"Target accents: {self.target_accents}")

    # ─────────────────── Data Loading ───────────────────

    def load_speaker_info(self) -> None:
        """Load speaker info."""
        logger.info("Loading speaker info...")

        if not self.speaker_info_file.exists():
            raise FileNotFoundError(f"Speaker info file not found: {self.speaker_info_file}")

        with open(self.speaker_info_file, 'r') as f:
            lines = f.readlines()

        for line in lines[1:]:
            parts = line.strip().split()
            if len(parts) >= 5:
                speaker_id = parts[0]
                age = parts[1] if parts[1] != '' else 'unknown'
                gender = parts[2] if parts[2] != '' else 'unknown'
                accent = parts[3] if len(parts) > 3 else 'unknown'
                region = ' '.join(parts[4:]) if len(parts) > 4 else 'unknown'

                self.speakers[speaker_id] = SpeakerInfo(
                    speaker_id=speaker_id,
                    age=age,
                    gender=gender,
                    accent=accent,
                    region=region
                )

        logger.info(f"Loaded {len(self.speakers)} speakers")
        accent_dist = Counter(speaker.accent for speaker in self.speakers.values())
        logger.info("Accent distribution:")
        for accent, count in accent_dist.most_common():
            logger.info(f"  {accent}: {count} speakers")

    def scan_audio_files(self) -> None:
        """Scan audio files and build sample list."""
        logger.info("Scanning audio files...")
        samples_count = 0

        for speaker_id, speaker_info in self.speakers.items():
            speaker_txt_dir = self.txt_dir / speaker_id
            speaker_wav_dir = self.wav_dir / speaker_id

            if not speaker_txt_dir.exists() or not speaker_wav_dir.exists():
                continue

            txt_files = glob.glob(str(speaker_txt_dir / "*.txt"))

            for txt_file in txt_files:
                txt_path = Path(txt_file)
                sentence_id = txt_path.stem.split('_')[-1]

                with open(txt_path, 'r') as f:
                    text = f.read().strip()

                audio_file = speaker_wav_dir / f"{speaker_id}_{sentence_id}_mic1.flac"

                if audio_file.exists():
                    sample = AudioSample(
                        speaker_id=speaker_id,
                        sentence_id=sentence_id,
                        text=text,
                        audio_path=str(audio_file),
                        speaker_info=speaker_info
                    )
                    self.samples.append(sample)
                    samples_count += 1

        logger.info(f"Scan complete, found {samples_count} audio samples")

    # ─────────────────── Sentence Matching ───────────────────

    def find_paired_sentences(self) -> Dict[str, Dict]:
        """
        Find paired sentences for locate experiments (multi-accent).

        Strict text matching: all speakers within each accent must have identical text,
        and it must match the English standard text exactly.
        """
        logger.info("Finding paired sentences...")

        sentence_groups = defaultdict(list)
        for sample in self.samples:
            sentence_groups[sample.sentence_id].append(sample)

        paired_sentences = {}

        for sentence_id, samples in sentence_groups.items():
            accent_groups = defaultdict(list)
            for sample in samples:
                accent_groups[sample.speaker_info.accent].append(sample)

            # Collect standard samples
            standard_samples = []
            for accent in self.standard_accents:
                if accent in accent_groups:
                    standard_samples.extend(accent_groups[accent])

            if not standard_samples:
                continue

            # Strict text consistency: all English speakers must match
            standard_texts = set(s.text for s in standard_samples)
            if len(standard_texts) != 1:
                continue
            standard_text = standard_samples[0].text

            # Collect each target accent (check text consistency independently)
            valid_accents = {}
            for target_accent in self.target_accents:
                if target_accent not in accent_groups:
                    continue
                acc_samples = accent_groups[target_accent]
                acc_texts = set(s.text for s in acc_samples)
                # Strict: consistent within accent + matches English
                if len(acc_texts) == 1 and acc_samples[0].text == standard_text:
                    valid_accents[target_accent] = acc_samples

            if not valid_accents:
                continue

            paired_sentences[sentence_id] = {
                'text': standard_text,
                'standard_samples': standard_samples,
                'accent_samples': valid_accents,
            }

        logger.info(f"Found {len(paired_sentences)} suitable paired sentences")
        for acc in self.target_accents:
            count = sum(1 for s in paired_sentences.values() if acc in s['accent_samples'])
            logger.info(f"  {acc}: {count} sentences covered")

        return paired_sentences

    # ─────────────────── Audio Utils ───────────────────

    def load_audio(self, audio_path: str) -> np.ndarray:
        audio, sr = librosa.load(audio_path, sr=None)
        if sr != self.target_sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sample_rate)
        return audio

    def _get_audio_cache_path(self, audio_path: str) -> Path:
        audio_path = Path(audio_path)
        cache_filename = audio_path.stem + ".pt"
        return self.audio_cache_dir / cache_filename

    def preprocess_and_cache_audio(self, audio_path: str) -> str:
        cache_path = self._get_audio_cache_path(audio_path)
        if cache_path.exists():
            return str(cache_path)
        audio = self.load_audio(audio_path)
        audio_tensor = torch.from_numpy(audio).float()
        cache_data = {
            'audio': audio_tensor,
            'sample_rate': self.target_sample_rate,
            'original_path': audio_path
        }
        torch.save(cache_data, cache_path)
        return str(cache_path)

    def batch_preprocess_audios(self, audio_paths: List[str]) -> Dict[str, str]:
        logger.info(f"Batch preprocessing {len(audio_paths)} audio files...")
        cache_mapping = {}
        for audio_path in tqdm(audio_paths, desc="Preprocessing audio"):
            cache_path = self.preprocess_and_cache_audio(audio_path)
            cache_mapping[audio_path] = cache_path
        logger.info(f"Audio preprocessing done, cache size: {self._get_cache_size():.2f} GB")
        return cache_mapping

    def _get_cache_size(self) -> float:
        if not hasattr(self, 'audio_cache_dir') or not self.audio_cache_dir.exists():
            return 0.0
        total_size = sum(f.stat().st_size for f in self.audio_cache_dir.glob("*.pt"))
        return total_size / (1024 ** 3)

    @staticmethod
    def _get_audio_duration(audio_path: str) -> float:
        try:
            return librosa.get_duration(path=audio_path)
        except Exception as e:
            logger.warning(f"Failed to get audio duration {audio_path}: {e}")
            return 0.0

    # ─────────────────── Duration Pairing ───────────────────

    def _create_duration_based_pairs(self, standard_speakers: List[Dict],
                                     accent_speakers: List[Dict],
                                     max_pairs: int) -> List[Tuple[Dict, Dict, float]]:
        """Create optimal pairs based on duration difference."""
        std_durations = {s['speaker_id']: self._get_audio_duration(s['audio_path'])
                         for s in standard_speakers}
        acc_durations = {a['speaker_id']: self._get_audio_duration(a['audio_path'])
                         for a in accent_speakers}

        all_pairs = []
        for std in standard_speakers:
            for acc in accent_speakers:
                diff = abs(std_durations[std['speaker_id']] - acc_durations[acc['speaker_id']])
                all_pairs.append((std, acc, diff))

        all_pairs.sort(key=lambda x: x[2])
        selected = all_pairs[:max_pairs]

        if selected:
            diffs = [p[2] for p in selected]
            logger.debug(f"  Selected {len(selected)} pairs, duration diff: "
                         f"mean={np.mean(diffs):.3f}s, "
                         f"median={np.median(diffs):.3f}s, "
                         f"max={np.max(diffs):.3f}s")
        return selected

    # ─────────────────── Build Dataset ───────────────────

    def create_experiment_dataset(self, paired_sentences: Dict[str, Dict],
                                  max_sentences: int = 50,
                                  max_pairs_per_sentence: int = 1000,
                                  duration_based_pairing: bool = True,
                                  max_speakers_per_group: Optional[int] = None) -> Dict:
        """
        Create experiment dataset (multi-accent).

        For each target accent, builds pairs independently.
        When max_speakers_per_group is set, selects top-N speakers
        with best sentence coverage for each accent pair.
        """
        logger.info("Creating experiment dataset...")
        if max_speakers_per_group:
            logger.info(f"Speaker limit mode: max {max_speakers_per_group} per group")

        # Sort by quality: prefer sentences covering more accents
        sorted_sentences = sorted(
            paired_sentences.items(),
            key=lambda x: (len(x[1]['accent_samples']),
                           len(x[1]['standard_samples']) + sum(len(v) for v in x[1]['accent_samples'].values())),
            reverse=True
        )
        selected_sentences = sorted_sentences[:max_sentences]

        # If speaker limit set, select top-N speakers per accent
        selected_speakers_per_accent = {}
        if max_speakers_per_group:
            for target_accent in self.target_accents:
                # Count sentence coverage per accent speaker
                acc_speaker_coverage = Counter()
                for _, sinfo in selected_sentences:
                    if target_accent in sinfo['accent_samples']:
                        for sample in sinfo['accent_samples'][target_accent]:
                            acc_speaker_coverage[sample.speaker_id] += 1

                # Count sentence coverage per standard speaker for this accent
                std_speaker_coverage = Counter()
                for _, sinfo in selected_sentences:
                    if target_accent in sinfo['accent_samples']:
                        for sample in sinfo['standard_samples']:
                            std_speaker_coverage[sample.speaker_id] += 1

                # Select top-N
                top_acc = [sid for sid, _ in acc_speaker_coverage.most_common(max_speakers_per_group)]
                top_std = [sid for sid, _ in std_speaker_coverage.most_common(max_speakers_per_group)]

                selected_speakers_per_accent[target_accent] = {
                    'standard': set(top_std),
                    'accent': set(top_acc),
                }
                logger.info(f"  {target_accent}: selected standard={top_std}, accent={top_acc}")

        experiment_dataset = {
            'metadata': {
                'dataset_name': 'VCTK_Locate_Experiment',
                'creation_time': str(np.datetime64('now')),
                'num_sentences': len(selected_sentences),
                'target_sample_rate': self.target_sample_rate,
                'standard_accents': self.standard_accents,
                'target_accents': self.target_accents,
                'max_speakers_per_group': max_speakers_per_group,
            },
            'sentences': {}
        }

        if max_speakers_per_group and selected_speakers_per_accent:
            experiment_dataset['metadata']['selected_speakers'] = {
                acc: {'standard': sorted(v['standard']), 'accent': sorted(v['accent'])}
                for acc, v in selected_speakers_per_accent.items()
            }

        all_pairs_meta = []

        for sentence_id, sentence_info in tqdm(selected_sentences, desc="Building pairs"):
            text = sentence_info['text']

            # Collect standard speakers for this sentence
            all_standard_dicts = []
            for sample in sentence_info['standard_samples']:
                all_standard_dicts.append({
                    'speaker_id': sample.speaker_id,
                    'audio_path': sample.audio_path,
                    'accent': sample.speaker_info.accent,
                    'gender': sample.speaker_info.gender,
                    'region': sample.speaker_info.region,
                })

            # Collect accent speakers for this sentence
            all_accent_dicts = {}
            for acc_name, acc_samples in sentence_info['accent_samples'].items():
                all_accent_dicts[acc_name] = []
                for sample in acc_samples:
                    all_accent_dicts[acc_name].append({
                        'speaker_id': sample.speaker_id,
                        'audio_path': sample.audio_path,
                        'accent': sample.speaker_info.accent,
                        'gender': sample.speaker_info.gender,
                        'region': sample.speaker_info.region,
                    })

            sentence_data = {
                'sentence_id': sentence_id,
                'text': text,
                'standard_speakers': all_standard_dicts,
                'accent_speakers': [],
                'pairs': [],
            }

            # Merge all accent speakers into list
            for acc_dicts in all_accent_dicts.values():
                sentence_data['accent_speakers'].extend(acc_dicts)

            # Audio caching
            if self.cache_audio:
                all_paths = [s['audio_path'] for s in all_standard_dicts]
                for acc_dicts in all_accent_dicts.values():
                    all_paths.extend(s['audio_path'] for s in acc_dicts)
                cache_mapping = self.batch_preprocess_audios(all_paths)
                for s in sentence_data['standard_speakers']:
                    s['audio_cache_path'] = cache_mapping[s['audio_path']]
                for s in sentence_data['accent_speakers']:
                    s['audio_cache_path'] = cache_mapping[s['audio_path']]

            # Build pairs for each accent
            for acc_name, acc_dicts in all_accent_dicts.items():
                if not all_standard_dicts or not acc_dicts:
                    continue

                # Filter to selected speakers if limit is set
                if max_speakers_per_group and acc_name in selected_speakers_per_accent:
                    sel = selected_speakers_per_accent[acc_name]
                    std_for_pair = [s for s in all_standard_dicts if s['speaker_id'] in sel['standard']]
                    acc_for_pair = [a for a in acc_dicts if a['speaker_id'] in sel['accent']]
                else:
                    std_for_pair = all_standard_dicts
                    acc_for_pair = acc_dicts

                if not std_for_pair or not acc_for_pair:
                    continue

                if duration_based_pairing:
                    pairs = self._create_duration_based_pairs(
                        std_for_pair, acc_for_pair, max_pairs_per_sentence
                    )
                    for std, acc, diff in pairs:
                        pair = {
                            'pair_id': f"{sentence_id}_{std['speaker_id']}_vs_{acc['speaker_id']}",
                            'standard': std,
                            'accent': acc,
                            'contrast': f"{std['accent']} vs {acc['accent']}",
                            'duration_diff': diff,
                        }
                        sentence_data['pairs'].append(pair)
                        all_pairs_meta.append((pair, diff))
                else:
                    for std in std_for_pair:
                        for acc in acc_for_pair:
                            pair = {
                                'pair_id': f"{sentence_id}_{std['speaker_id']}_vs_{acc['speaker_id']}",
                                'standard': std,
                                'accent': acc,
                                'contrast': f"{std['accent']} vs {acc['accent']}",
                                'duration_diff': 0.0,
                            }
                            sentence_data['pairs'].append(pair)
                            all_pairs_meta.append((pair, 0.0))

            experiment_dataset['sentences'][sentence_id] = sentence_data

        # Global sort by duration_diff
        logger.info("Globally sorting all pairs by duration_diff...")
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

            logger.info(f"Duration stats (all {total_pairs} pairs): "
                         f"mean={np.mean(all_diffs):.3f}s, "
                         f"median={np.median(all_diffs):.3f}s, "
                         f"max={np.max(all_diffs):.3f}s")

        # Per-accent pair counts
        for acc in self.target_accents:
            acc_count = sum(1 for p, _ in all_pairs_meta if p['accent']['accent'] == acc)
            logger.info(f"  {acc}: {acc_count} pairs")

        logger.info(f"Dataset created: {len(selected_sentences)} sentences, {total_pairs} pairs")
        return experiment_dataset

    def save_dataset(self, dataset: Dict, output_path: str) -> None:
        """Save dataset to file."""
        logger.info(f"Saving dataset to: {output_path}")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        logger.info("Dataset saved.")

    def build_dataset(self, output_path: str, max_sentences: int = 50,
                      max_pairs_per_sentence: int = 1000,
                      duration_based_pairing: bool = True,
                      max_speakers_per_group: Optional[int] = None) -> Dict:
        """Build full experiment dataset."""
        logger.info("Building VCTK locate experiment dataset")
        logger.info(f"Target accents: {self.target_accents}")
        logger.info(f"Pairing strategy: {'Duration-based' if duration_based_pairing else 'Full combination'}")
        if max_speakers_per_group:
            logger.info(f"Speaker limit: max {max_speakers_per_group} per group")

        self.load_speaker_info()
        self.scan_audio_files()
        paired_sentences = self.find_paired_sentences()

        if not paired_sentences:
            raise ValueError("No suitable paired sentences found, check dataset")

        dataset = self.create_experiment_dataset(
            paired_sentences, max_sentences,
            max_pairs_per_sentence, duration_based_pairing,
            max_speakers_per_group
        )
        self.save_dataset(dataset, output_path)
        return dataset


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Build VCTK Locate experiment dataset')
    parser.add_argument('--max-speakers', type=int, default=None,
                        help='Max speakers per group (e.g. 4 for 4v4 mode)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output file path (auto-generated if not specified)')
    args = parser.parse_args()

    vctk_root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "vctk")
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

    if args.output:
        output_path = args.output
    elif args.max_speakers:
        output_path = f"{base_dir}/vctk_locate_dataset_{args.max_speakers}v{args.max_speakers}.json"
    else:
        output_path = f"{base_dir}/vctk_locate_dataset.json"

    if not os.path.exists(vctk_root):
        logger.error(f"VCTK dataset path not found: {vctk_root}")
        return

    # The paired JSON references source audio directly. Feature caching is an
    # optional model-side optimization and should not be required for setup.
    builder = VCTKDatasetBuilder(vctk_root, cache_audio=False)

    try:
        dataset = builder.build_dataset(
            output_path,
            max_sentences=50,
            max_pairs_per_sentence=1000,
            duration_based_pairing=True,
            max_speakers_per_group=args.max_speakers,
        )

        metadata = dataset['metadata']
        logger.info(f"Dataset built successfully!")
        logger.info(f"  Sentences: {metadata['num_sentences']}")
        logger.info(f"  Pairs: {metadata['total_pairs']}")
        logger.info(f"  Pairing strategy: {metadata['pairing_strategy']}")
        if args.max_speakers:
            logger.info(f"  Speaker limit: {args.max_speakers}v{args.max_speakers}")
            if 'selected_speakers' in metadata:
                for acc, spks in metadata['selected_speakers'].items():
                    logger.info(f"    {acc}: std={spks['standard']}, acc={spks['accent']}")
        if 'duration_statistics_all' in metadata:
            ds = metadata['duration_statistics_all']
            logger.info(f"  Duration diff: mean={ds['mean_diff']:.3f}s, "
                         f"median={ds['median_diff']:.3f}s, "
                         f"max={ds['max_diff']:.3f}s")
        logger.info(f"  Output: {output_path}")

    except Exception as e:
        logger.error(f"Dataset build failed: {e}")
        raise


if __name__ == "__main__":
    main()
