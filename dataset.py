# dataset.py — minimal loader that works the already-cleaned JSON which is saved in label_files/dataset_clean.json

import os
import json
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset
import torchaudio


class ASREvalDataset(Dataset):
    def __init__(
        self,
        labels_json_path: str,
        wav_dir: str,
        target_sr: Optional[int] = None,
        return_text: bool = True,
        strict_exist_check: bool = True,
    ):
        """
        Args:
            labels_json_path: path to CLEANED JSON (e.g., ./label_files/dataset_clean.json)
            wav_dir: directory holding WAV files (e.g., ./wav_files)
            target_sr: if set, resample audio to this sample rate (e.g., 16000)
            return_text: if True, include 'transcript' in items (ASSUMED CLEAN)
            strict_exist_check: if True, raise if a referenced WAV is missing
        """
        super().__init__()
        self.wav_dir = wav_dir
        self.return_text = return_text
        self.target_sr = target_sr
        self._resamplers = {}

        with open(labels_json_path, "r", encoding="utf-8") as f:
            self.samples: List[Dict[str, str]] = json.load(f)

        if strict_exist_check:
            missing = [
                r["audio_path"] for r in self.samples
                if not os.path.exists(os.path.join(self.wav_dir, r["audio_path"]))
            ]
            if missing:
                raise FileNotFoundError(f"{len(missing)} missing WAV(s), e.g. {missing[:3]}")

    def __len__(self) -> int:
        return len(self.samples)

    def _get_resampler(self, orig_sr: int):
        if self.target_sr is None or self.target_sr == orig_sr:
            return None
        key = (orig_sr, self.target_sr)
        if key not in self._resamplers:
            self._resamplers[key] = torchaudio.transforms.Resample(orig_sr, self.target_sr)
        return self._resamplers[key]

    def __getitem__(self, idx: int) -> Dict:
        rec = self.samples[idx]
        wav_path = os.path.join(self.wav_dir, rec["audio_path"])

        # Load audio
        waveform, sr = torchaudio.load(wav_path)  # (C, T)
        if waveform.dtype != torch.float32:
            waveform = waveform.float()

        # Downmix to mono if needed
        if waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Optional resample
        resampler = self._get_resampler(sr)
        if resampler is not None:
            waveform = resampler(waveform)
            sr = self.target_sr

        item = {
            "waveform": waveform.squeeze(0),  # (T,)
            "sample_rate": sr,
            "audio_path": rec["audio_path"],
            "duration_sec": float(waveform.shape[-1]) / float(sr) if sr else None,
        }
        if self.return_text:
            item["transcript"] = rec["transcript"]  # already cleaned upstream
        return item


def collate_fn(batch: List[Dict]) -> Dict:
    waves = [b["waveform"] for b in batch]
    lengths = torch.tensor([w.shape[-1] for w in waves], dtype=torch.long)
    padded = torch.nn.utils.rnn.pad_sequence(waves, batch_first=True)

    out = {
        "waveforms": padded,
        "lengths": lengths,
        "sample_rates": torch.tensor([b["sample_rate"] for b in batch], dtype=torch.long),
        "audio_paths": [b["audio_path"] for b in batch],
        "durations": torch.tensor([b.get("duration_sec", 0.0) or 0.0 for b in batch], dtype=torch.float32),
    }
    if "transcript" in batch[0]:
        out["transcripts"] = [b["transcript"] for b in batch]
    return out


# Minimal smoke test
if __name__ == "__main__":
    from torch.utils.data import DataLoader
    ds = ASREvalDataset("./label_files/dataset_clean.json", "./wav_files", target_sr=16000)
    dl = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_fn)
    b = next(iter(dl))
    print(b["waveforms"].shape, b["lengths"][:4])
